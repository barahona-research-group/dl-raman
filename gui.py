import argparse
import contextlib
import errno
import html
import json
import os
import platform
import queue
import subprocess
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

import analyse
from src.preprocessing_settings import DEFAULT_PREPROCESSING_SETTINGS


CODE_DIR = Path(__file__).resolve().parent
SUPPORTED_GUI_EXTENSIONS = {".mat", ".pkl", ".wdf", ".lif", ".tif", ".tiff"}
LEICA_EXTENSIONS = {".lif", ".tif", ".tiff"}


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Deep Learning-Enhanced Raman Microspectroscopy</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f7f4;
      --panel: #ffffff;
      --panel-soft: #f1f3ef;
      --text: #1e2420;
      --muted: #667067;
      --line: #dbe1d8;
      --accent: #22795b;
      --accent-dark: #176349;
      --danger: #a13b34;
      --focus: rgba(34, 121, 91, 0.22);
      --shadow: 0 18px 45px rgba(32, 40, 34, 0.12);
    }

    * { box-sizing: border-box; }
    [hidden] { display: none !important; }

    body {
      margin: 0;
      min-height: 100vh;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }

    main {
      width: min(1180px, calc(100vw - 32px));
      margin: 0 auto;
      padding: 30px 0;
    }

    header {
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 20px;
      margin-bottom: 22px;
    }

    h1, h2 {
      margin: 0;
      font-weight: 720;
      line-height: 1.1;
    }

    h1 { font-size: 28px; }
    h2 { font-size: 15px; }

    .sub {
      margin-top: 8px;
      color: var(--muted);
      font-size: 14px;
    }

    .sub a {
      color: var(--accent);
      text-decoration-thickness: 1px;
      text-underline-offset: 2px;
    }

    .grid {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      gap: 18px;
      align-items: stretch;
    }

    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
      display: flex;
      flex-direction: column;
      min-height: 0;
    }

    .panel-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      height: 58px;
      padding: 10px 18px;
      border-bottom: 1px solid var(--line);
    }

    .panel-title {
      display: grid;
      gap: 3px;
      min-width: 0;
    }

    .panel-kicker {
      color: #8a948d;
      font-size: 11px;
      font-weight: 550;
      line-height: 1.15;
    }

    .panel-kicker.placeholder {
      visibility: hidden;
    }

    .panel-title.centered {
      height: 100%;
      display: flex;
      align-items: center;
    }

    .panel-title.centered h2 {
      transform: translateY(2px);
    }

    .panel-head .toolbar button {
      min-height: 34px;
    }

    .panel-body { padding: 18px 20px 20px; }

    #inputPanel {
      align-self: start;
      overflow: visible;
      width: 100%;
    }

    #paramsPanel {
      align-self: start;
      width: 100%;
    }

    .file-browser {
      flex: 1;
      height: auto;
      min-height: 0;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
    }

    .toolbar {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      align-items: center;
    }

    button {
      min-height: 38px;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #ffffff;
      color: var(--text);
      padding: 0 13px;
      font: inherit;
      font-size: 14px;
      cursor: pointer;
    }

    button:hover { border-color: #bdc8bf; background: #fbfcfb; }
    button:focus-visible, input:focus-visible, select:focus-visible {
      outline: 3px solid var(--focus);
      outline-offset: 1px;
    }

    button.primary {
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
      font-weight: 650;
    }

    button.primary:hover {
      background: var(--accent-dark);
      border-color: var(--accent-dark);
    }

    button:disabled {
      cursor: not-allowed;
      opacity: 0.55;
    }

    .file-list {
      display: grid;
      gap: 8px;
      margin: 0;
      padding: 0;
      list-style: none;
    }

    .file-row {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto auto;
      gap: 10px;
      align-items: center;
      padding: 10px 12px;
      background: var(--panel-soft);
      border: 1px solid var(--line);
      border-radius: 7px;
      min-height: 42px;
    }

    .file-name {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-size: 14px;
      font-weight: 620;
    }

    .file-ext {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
    }

    .scan-details {
      grid-column: 1 / -1;
      width: 100%;
      font-size: 12px;
    }

    .scan-details {
      color: var(--muted);
      overflow-wrap: anywhere;
    }

    .remove-file {
      display: inline-grid;
      place-items: center;
      width: 26px;
      min-height: 26px;
      padding: 0;
      border-radius: 50%;
      color: var(--muted);
      line-height: 1;
    }

    .remove-file:hover {
      color: var(--danger);
      border-color: #d4b8b4;
      background: #fff7f6;
    }

    .icon-button {
      display: inline-grid;
      place-items: center;
      width: 34px;
      min-height: 34px;
      padding: 0;
      color: var(--muted);
      font-size: 18px;
      line-height: 1;
    }

    .icon-button.copied {
      color: var(--accent);
      border-color: #9fc9ba;
      background: #f2faf7;
    }

    .empty {
      display: grid;
      place-items: center;
      flex: 1;
      min-height: 0;
      border: 1px dashed #cbd4cc;
      border-radius: 8px;
      color: var(--muted);
      background: #fbfbf9;
      text-align: center;
      padding: 20px;
    }

    form {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
    }

    .field {
      display: grid;
      gap: 7px;
    }

    .field.wide { grid-column: 1 / -1; }

    .label-row {
      display: flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
    }

    .help {
      position: relative;
      display: inline-grid;
      place-items: center;
      width: 18px;
      min-height: 18px;
      padding: 0;
      border-radius: 50%;
      color: var(--muted);
      font-size: 11px;
      font-weight: 750;
      line-height: 1;
    }

    .help::before {
      content: "?";
    }

    .help::after {
      content: attr(data-tip);
      position: absolute;
      left: 50%;
      bottom: calc(100% + 8px);
      z-index: 4;
      width: min(230px, 72vw);
      transform: translateX(-50%);
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #17201b;
      color: #e7efe9;
      box-shadow: 0 10px 24px rgba(32, 40, 34, 0.16);
      font-size: 12px;
      font-weight: 500;
      line-height: 1.35;
      text-transform: none;
      white-space: normal;
      opacity: 0;
      pointer-events: none;
      transition: opacity 120ms ease, transform 120ms ease;
    }

    .help:hover::after,
    .help:focus-visible::after {
      opacity: 1;
      transform: translateX(-50%) translateY(-2px);
    }

    .help.below::after {
      top: calc(100% + 8px);
      bottom: auto;
    }

    .help.below:hover::after,
    .help.below:focus-visible::after {
      transform: translateX(-50%) translateY(2px);
    }

    .output-picker {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto auto;
      gap: 8px;
    }

    label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 680;
      text-transform: uppercase;
    }

    input, select {
      width: 100%;
      min-height: 38px;
      border: 1px solid var(--line);
      border-radius: 7px;
      background: #ffffff;
      color: var(--text);
      font: inherit;
      font-size: 14px;
      padding: 0 10px;
    }

    .checks {
      grid-column: 1 / -1;
      display: grid;
      gap: 8px;
      margin-top: 2px;
    }

    .check-line {
      display: flex;
      align-items: center;
      gap: 6px;
      min-width: 0;
    }

    .check {
      display: flex;
      align-items: center;
      gap: 9px;
      color: var(--text);
      font-size: 14px;
    }

    .check input {
      width: 16px;
      min-height: 16px;
      accent-color: var(--accent);
    }

    .preprocessing-button {
      margin-left: auto;
      min-height: 28px;
      padding: 0 8px;
      font-size: 12px;
    }

    .custom-tag { margin-left: 5px; color: var(--accent); font-size: 11px; }

    .preprocessing-dialog {
      width: min(520px, calc(100vw - 32px));
      max-height: calc(100vh - 48px);
      overflow-y: auto;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 22px;
      color: var(--text);
      background: var(--panel);
      box-shadow: var(--shadow);
    }

    .preprocessing-dialog::backdrop { background: rgba(20, 30, 24, 0.4); }
    .preprocessing-dialog h2 { margin: 0; font-size: 19px; }
    .preprocessing-dialog p { color: var(--muted); font-size: 13px; line-height: 1.5; }
    .preprocessing-dialog form { display: block; }
    .preprocessing-stage { padding: 14px 0; border-top: 1px solid var(--line); }
    .preprocessing-stage .check { text-transform: none; }
    .preprocessing-method { color: var(--muted); font-size: 12px; font-weight: 400; }
    .preprocessing-stage fieldset {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 12px;
      margin: 10px 0 0;
      padding: 0;
      border: 0;
      min-width: 0;
    }
    .preprocessing-stage fieldset:disabled { opacity: 0.45; }
    .preprocessing-actions { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
    .preprocessing-actions button:first-child { margin-right: auto; }

    .advanced {
      grid-column: 1 / -1;
      border-top: 1px solid var(--line);
      padding-top: 4px;
    }

    .advanced summary {
      display: flex;
      align-items: center;
      min-height: 34px;
      color: var(--muted);
      font-size: 12px;
      font-weight: 760;
      text-transform: uppercase;
      cursor: pointer;
      user-select: none;
      list-style: none;
    }

    .advanced summary::marker { display: none; }

    .advanced summary::before {
      content: "+";
      display: inline-grid;
      place-items: center;
      width: 18px;
      height: 18px;
      margin-right: 7px;
      border: 1px solid var(--line);
      border-radius: 50%;
      color: var(--muted);
      font-size: 13px;
      line-height: 1;
    }

    .advanced[open] summary::before {
      content: "-";
    }

    .advanced-grid {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 14px;
      padding-top: 10px;
    }

    .status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      min-height: 30px;
      padding: 0 10px;
      border-radius: 999px;
      background: var(--panel-soft);
      color: var(--muted);
      font-size: 13px;
      font-weight: 650;
    }

    .dot {
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #99a49b;
    }

    .status.running .dot { background: #c68a22; }
    .status.done .dot { background: var(--accent); }
    .status.error .dot { background: var(--danger); }

    pre {
      margin: 0;
      height: 360px;
      overflow: auto;
      padding: 15px;
      border-radius: 8px;
      background: #17201b;
      color: #e7efe9;
      font: 13px/1.55 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      white-space: pre-wrap;
    }

    .result {
      margin-top: 12px;
      color: var(--muted);
      font-size: 13px;
      overflow-wrap: anywhere;
    }

    .result-action {
      margin-right: 10px;
      min-height: 30px;
      padding: 0 10px;
      color: var(--accent);
      font-weight: 650;
    }

    #progressText { color: var(--muted); font-size: 13px; margin-bottom: 8px; overflow-wrap: anywhere; }
    #progress { width: 100%; height: 8px; margin-bottom: 12px; accent-color: var(--accent); }

    @media (max-width: 900px) {
      main { width: min(100vw - 24px, 720px); padding: 18px 0; }
      header { align-items: flex-start; flex-direction: column; }
      .grid { grid-template-columns: 1fr; }
      .panel-head { height: auto; min-height: 58px; }
      #inputPanel .panel-head {
        display: grid;
        grid-template-columns: 1fr;
        align-items: start;
      }
      #inputPanel .toolbar {
        width: 100%;
      }
      #inputPanel .toolbar button {
        flex: 1 1 130px;
      }
      form { grid-template-columns: 1fr; }
      .advanced-grid { grid-template-columns: 1fr; }
    }
  </style>
</head>
<body>
  <main>
    <header>
      <div>
        <h1>Deep Learning-Enhanced Raman Microspectroscopy</h1>
        <div class="sub">Analyze Raman imaging data using the pipeline described in <a href="https://doi.org/10.1126/sciadv.aec5080" target="_blank" rel="noopener noreferrer">Georgiev et al., Science Advances (2026)</a>.</div>
      </div>
      <div id="status" class="status"><span class="dot"></span><span>Idle</span></div>
    </header>

    <div class="grid">
      <section id="inputPanel" class="panel">
        <div class="panel-head">
          <div class="panel-title">
            <div class="label-row">
              <h2>Input Scans</h2>
              <button class="help below" type="button" aria-label="Input files help" data-tip="Select files to add their scans. Leica acquisitions and Z layers appear as separate rows; remove any you do not want. Spectral axes must match."></button>
            </div>
            <div class="panel-kicker">Supported: WITec (.mat), Leica (.lif, .ome.tif, .ome.tiff), Renishaw (.wdf), RamanSPy (.pkl)</div>
          </div>
          <div class="toolbar">
            <button id="selectFiles" type="button" title="Choose one or more Raman files. You can add more files later.">Select Files</button>
            <button id="clearFiles" type="button">Clear</button>
          </div>
        </div>
        <div id="fileBrowser" class="panel-body file-browser">
          <ul id="files" class="file-list"></ul>
          <div id="empty" class="empty">No scans selected</div>
        </div>
      </section>

      <aside id="paramsPanel" class="panel">
        <div class="panel-head">
          <div class="panel-title centered">
            <h2>Parameters</h2>
          </div>
        </div>
        <div class="panel-body">
          <form id="params">
            <div class="field wide">
              <div class="label-row">
                <label for="experimentName">Experiment Name</label>
                <button class="help" type="button" aria-label="Experiment name help" data-tip="Name used as the prefix for the timestamped results folder."></button>
              </div>
              <input id="experimentName" name="experiment_name" value="experiment">
            </div>
            <div class="field wide">
              <div class="label-row">
                <label for="outputFolder">Output Folder</label>
                <button class="help" type="button" aria-label="Output folder help" data-tip="Parent folder where the results folder will be created."></button>
              </div>
              <div class="output-picker">
                <input id="outputFolder" readonly value="Default: project folder">
                <button id="selectOutput" type="button">Select</button>
                <button id="clearOutput" type="button">Default</button>
              </div>
            </div>
            <div class="field wide">
              <div class="label-row">
                <label for="method">Method</label>
              </div>
              <select id="method" name="method">
                <option value="neural" selected>Neural network</option>
                <option value="vca-nnls">VCA + NNLS</option>
              </select>
              <div id="methodHint" class="panel-kicker">Learns endmembers and abundances by training an autoencoder.</div>
            </div>
            <div class="field">
              <div class="label-row">
                <label for="numEndmembers">Endmembers</label>
                <button class="help" type="button" aria-label="Endmembers help" data-tip="Number of chemical components to unmix from the data."></button>
              </div>
              <input id="numEndmembers" name="num_endmembers" type="number" min="1" step="1" value="10">
            </div>
            <div class="field neural-only">
              <div class="label-row">
                <label for="epochs">Epochs</label>
                <button class="help" type="button" aria-label="Epochs help" data-tip="Number of training passes through the spectra."></button>
              </div>
              <input id="epochs" name="epochs" type="number" min="1" step="1" value="5">
            </div>
            <div class="checks">
              <div class="check-line">
                <label class="check"><input id="skipPreprocessing" name="skip_preprocessing" type="checkbox"> Skip preprocessing</label>
                <button class="help" type="button" aria-label="Skip preprocessing help" data-tip="Skips cropping, despiking, smoothing and baseline correction. All loaded spectra are still divided by one shared maximum spectrum norm."></button>
                <button id="preprocessingSettingsButton" class="preprocessing-button" type="button">Settings…<span id="preprocessingStatus" class="custom-tag" title="Custom preprocessing" hidden>Custom</span></button>
              </div>
            </div>
            <details class="advanced">
              <summary>Advanced</summary>
              <div class="advanced-grid">
                <div class="field neural-only">
                  <div class="label-row">
                    <label for="loss">Loss</label>
                    <button class="help" type="button" aria-label="Loss help" data-tip="Training objective used to reconstruct spectra."></button>
                  </div>
                  <select id="loss" name="loss">
                    <option value="MSE_SAD" selected>MSE + SAD</option>
                    <option value="SAD">SAD</option>
                    <option value="MSE">MSE</option>
                    <option value="COSINE">COSINE</option>
                  </select>
                </div>
                <div class="field neural-only">
                  <div class="label-row">
                    <label for="batchSize">Batch</label>
                    <button class="help" type="button" aria-label="Batch size help" data-tip="Number of spectra processed in each training step."></button>
                  </div>
                  <input id="batchSize" name="batch_size" type="number" min="1" step="1" value="32">
                </div>
                <div class="field neural-only">
                  <div class="label-row">
                    <label for="learningRate">Learning Rate</label>
                    <button class="help" type="button" aria-label="Learning rate help" data-tip="Adam optimizer step size used during training."></button>
                  </div>
                  <input id="learningRate" name="learning_rate" type="number" min="0.000000000001" step="any" value="0.001">
                </div>
                <div class="field">
                  <div class="label-row">
                    <label for="seed">Seed</label>
                    <button class="help" type="button" aria-label="Seed help" data-tip="Random seed used to make runs more reproducible."></button>
                  </div>
                  <input id="seed" name="seed" type="number" min="0" max="4294967295" step="1" value="42">
                </div>
                <div class="field">
                  <div class="label-row">
                    <label for="maxVcaSpectra">Max VCA spectra</label>
                    <button class="help" type="button" aria-label="Maximum VCA spectra help" data-tip="Maximum spectra for extracting endmembers with VCA. Applies to VCA + NNLS and neural-network VCA initialization. Uses all spectra if fewer are available; otherwise takes a seeded random sample."></button>
                  </div>
                  <input id="maxVcaSpectra" name="max_vca_spectra" type="number" min="1" step="1" value="100000">
                </div>
                <div class="field">
                  <div class="label-row">
                    <label for="plotQuality">Plots</label>
                    <button class="help" type="button" aria-label="Plot quality help" data-tip="Numerical results are always saved. Shared endmember spectra are saved once per run."></button>
                  </div>
                  <select id="plotQuality" name="plot_quality">
                    <option value="preview" selected>Preview (150 DPI)</option>
                    <option value="publication">Publication (600 DPI)</option>
                    <option value="none">No plots</option>
                  </select>
                </div>
                <div class="field wide neural-only">
                  <div class="label-row">
                    <label for="trainedModel">Trained model (optional)</label>
                    <button class="help" type="button" aria-label="Trained model help" data-tip="Use a saved model.weights.h5 to skip training. Keep model.json alongside it and use matching preprocessing. Models are saved automatically after every epoch."></button>
                  </div>
                  <div class="output-picker">
                    <input id="trainedModel" readonly placeholder="Train a new model">
                    <button id="selectModel" type="button">Select</button>
                    <button id="clearModel" type="button">Clear</button>
                  </div>
                </div>
                <div class="checks">
                  <div class="check-line neural-only">
                    <label class="check"><input name="vca_init" type="checkbox" checked> VCA initialization</label>
                    <button class="help" type="button" aria-label="VCA initialization help" data-tip="Initializes endmember spectra using Vertex Component Analysis."></button>
                  </div>
                  <div class="check-line neural-only">
                    <label class="check"><input name="learning_rate_decay" type="checkbox" checked> Learning-rate decay</label>
                    <button class="help" type="button" aria-label="Learning-rate decay help" data-tip="Gradually reduces the learning rate during training."></button>
                  </div>
                  <div class="check-line">
                    <label class="check"><input name="include_pca" type="checkbox"> Include PCA analysis</label>
                    <button class="help" type="button" aria-label="Include PCA analysis help" data-tip="Adds PCA explained-variance analysis and a plot when plots are enabled."></button>
                  </div>
                  <div class="check-line">
                    <label class="check"><input name="save_raw" type="checkbox"> Save raw data</label>
                    <button class="help" type="button" aria-label="Save raw data help" data-tip="Saves parsed raw RamanSPy objects and arrays."></button>
                  </div>
                  <div class="check-line">
                    <label class="check"><input id="savePreprocessed" name="save_preprocessed" type="checkbox"> Save preprocessed data</label>
                    <button class="help" type="button" aria-label="Save preprocessed data help" data-tip="Saves spectra after preprocessing. Unavailable when preprocessing is skipped."></button>
                  </div>
                </div>
              </div>
            </details>
            <button id="run" class="primary wide" type="button">Run Analysis</button>
          </form>
        </div>
      </aside>

      <section class="panel" style="grid-column: 1 / -1;">
        <div class="panel-head">
          <h2>Run Log</h2>
          <button id="copyLog" class="icon-button" type="button" title="Copy log" aria-label="Copy log">&#x2398;</button>
        </div>
        <div class="panel-body">
          <div id="progressText" role="status" aria-live="polite"></div>
          <progress id="progress" hidden aria-label="Analysis progress"></progress>
          <pre id="log"></pre>
          <div id="result" class="result"></div>
        </div>
      </section>
    </div>
  </main>

  <dialog id="preprocessingDialog" class="preprocessing-dialog" aria-labelledby="preprocessingTitle">
    <h2 id="preprocessingTitle">Preprocessing</h2>
    <p>Settings apply to all selected scans. Global vector normalization is always applied after these stages.</p>
    <form id="preprocessingForm">
      <section class="preprocessing-stage" data-stage="crop">
        <label class="check"><input name="crop" type="checkbox"> Spectral cropping</label>
        <fieldset>
          <div class="field"><label for="cropMin">Minimum (cm⁻¹)</label><input id="cropMin" name="crop_min" type="number" step="any" placeholder="Full range"></div>
          <div class="field"><label for="cropMax">Maximum (cm⁻¹)</label><input id="cropMax" name="crop_max" type="number" step="any" placeholder="Full range"></div>
        </fieldset>
      </section>
      <section class="preprocessing-stage" data-stage="despike">
        <label class="check"><input name="despike" type="checkbox"> Spike removal <span class="preprocessing-method">Whitaker–Hayes</span></label>
        <fieldset>
          <div class="field"><label for="despikeThreshold">Threshold</label><input id="despikeThreshold" name="despike_threshold" type="number" min="0.000001" step="any" required></div>
          <div class="field"><label for="despikeKernel">Kernel size</label><input id="despikeKernel" name="despike_kernel" type="number" min="1" step="1" required></div>
        </fieldset>
      </section>
      <section class="preprocessing-stage" data-stage="smooth">
        <label class="check"><input name="smooth" type="checkbox"> Smoothing <span class="preprocessing-method">Whittaker</span></label>
        <fieldset>
          <div class="field wide"><label for="smoothLam">Strength (λ)</label><input id="smoothLam" name="smooth_lam" type="number" min="0.000001" step="any" required></div>
        </fieldset>
      </section>
      <section class="preprocessing-stage" data-stage="baseline">
        <label class="check"><input name="baseline" type="checkbox"> Baseline correction <span class="preprocessing-method">ASLS</span></label>
        <fieldset>
          <div class="field wide"><label for="baselineLam">Strength (λ)</label><input id="baselineLam" name="baseline_lam" type="number" min="0.000001" step="any" required></div>
        </fieldset>
      </section>
      <div class="preprocessing-actions">
        <button id="resetPreprocessing" type="button">Reset defaults</button>
        <button id="cancelPreprocessing" type="button">Cancel</button>
        <button class="primary" type="submit">Done</button>
      </div>
    </form>
  </dialog>

  <script>
    const filesEl = document.getElementById("files");
    const emptyEl = document.getElementById("empty");
    const statusEl = document.getElementById("status");
    const logEl = document.getElementById("log");
    const resultEl = document.getElementById("result");
    const inputPanelEl = document.getElementById("inputPanel");
    const fileBrowserEl = document.getElementById("fileBrowser");
    const paramsPanelEl = document.getElementById("paramsPanel");
    const outputFolderEl = document.getElementById("outputFolder");
    const runBtn = document.getElementById("run");
    const selectBtn = document.getElementById("selectFiles");
    const selectModelBtn = document.getElementById("selectModel");
    const clearModelBtn = document.getElementById("clearModel");
    const trainedModelEl = document.getElementById("trainedModel");
    const progressEl = document.getElementById("progress");
    const progressTextEl = document.getElementById("progressText");
    const clearBtn = document.getElementById("clearFiles");
    const selectOutputBtn = document.getElementById("selectOutput");
    const clearOutputBtn = document.getElementById("clearOutput");
    const copyLogBtn = document.getElementById("copyLog");
    const advancedEl = document.querySelector(".advanced");
    const skipPreprocessingEl = document.getElementById("skipPreprocessing");
    const savePreprocessedEl = document.getElementById("savePreprocessed");
    const methodEl = document.getElementById("method");
    const preprocessingButton = document.getElementById("preprocessingSettingsButton");
    const preprocessingDialog = document.getElementById("preprocessingDialog");
    const preprocessingForm = document.getElementById("preprocessingForm");
    const preprocessingDefaults = __PREPROCESSING_DEFAULTS__;
    let preprocessingSettings = { ...preprocessingDefaults };
    let pollTimer = null;
    let running = false;
    let usingModel = false;
    let modelEndmembers = null;

    function syncPreprocessingOptions() {
      const classical = methodEl.value === "vca-nnls";
      const activeModel = usingModel && !classical;
      document.getElementById("methodHint").textContent = classical
        ? "Finds endmembers with VCA, then fits nonnegative abundances. No training required."
        : "Learns endmembers and abundances by training an autoencoder.";
      document.querySelectorAll(".neural-only").forEach((group) => {
        group.hidden = classical;
        group.querySelectorAll("input, select, button").forEach((control) => {
          control.disabled = running || classical || (activeModel && ["epochs", "batch_size", "learning_rate", "loss", "vca_init", "learning_rate_decay"].includes(control.name));
        });
      });
      const endmembersEl = document.getElementById("numEndmembers");
      endmembersEl.closest(".field").classList.toggle("wide", classical);
      endmembersEl.disabled = running || activeModel;
      document.getElementById("seed").disabled = running || activeModel;
      if (activeModel && modelEndmembers) endmembersEl.value = modelEndmembers;
      savePreprocessedEl.disabled = running || skipPreprocessingEl.checked;
      preprocessingButton.disabled = running || skipPreprocessingEl.checked;
      document.getElementById("preprocessingStatus").hidden = skipPreprocessingEl.checked
        || !Object.keys(preprocessingDefaults).some((key) => preprocessingSettings[key] !== preprocessingDefaults[key]);
      if (running && preprocessingDialog.open) preprocessingDialog.close();
      const vcaEnabled = classical || document.querySelector('[name="vca_init"]').checked;
      const maxVcaEl = document.getElementById("maxVcaSpectra");
      maxVcaEl.disabled = running || activeModel || !vcaEnabled;
      maxVcaEl.setCustomValidity(!activeModel && vcaEnabled && Number(maxVcaEl.value) < Number(endmembersEl.value)
        ? "Max VCA spectra must be at least the endmember count." : "");
      window.requestAnimationFrame(syncInputPanelHeight);
    }

    skipPreprocessingEl.addEventListener("change", syncPreprocessingOptions);
    document.getElementById("params").addEventListener("input", syncPreprocessingOptions);

    function syncPreprocessingDialog() {
      preprocessingForm.querySelectorAll(".preprocessing-stage").forEach((stage) => {
        stage.querySelector("fieldset").disabled = !preprocessingForm.elements.namedItem(stage.dataset.stage).checked;
      });
      const minimum = preprocessingForm.elements.namedItem("crop_min");
      const maximum = preprocessingForm.elements.namedItem("crop_max");
      maximum.setCustomValidity(minimum.value !== "" && maximum.value !== "" && Number(maximum.value) <= Number(minimum.value)
        ? "The maximum Raman shift must be greater than the minimum." : "");
    }

    function fillPreprocessingDialog(settings) {
      Object.entries(settings).forEach(([key, value]) => {
        const control = preprocessingForm.elements.namedItem(key);
        if (control.type === "checkbox") control.checked = value;
        else control.value = value ?? "";
      });
      syncPreprocessingDialog();
    }

    preprocessingButton.addEventListener("click", () => {
      fillPreprocessingDialog(preprocessingSettings);
      preprocessingDialog.showModal();
    });
    preprocessingForm.addEventListener("input", syncPreprocessingDialog);
    document.getElementById("resetPreprocessing").addEventListener("click", () => fillPreprocessingDialog(preprocessingDefaults));
    document.getElementById("cancelPreprocessing").addEventListener("click", () => preprocessingDialog.close());
    preprocessingForm.addEventListener("submit", (event) => {
      event.preventDefault();
      if (!preprocessingForm.reportValidity()) return;
      preprocessingSettings = Object.fromEntries(Object.entries(preprocessingDefaults).map(([key, fallback]) => {
        const control = preprocessingForm.elements.namedItem(key);
        const value = control.type === "checkbox" ? control.checked
          : control.value !== "" ? Number(control.value)
          : key === "crop_min" || key === "crop_max" ? null : fallback;
        return [key, value];
      }));
      preprocessingDialog.close();
      syncPreprocessingOptions();
    });

    function setStatus(text, state = "") {
      statusEl.className = `status ${state}`;
      statusEl.querySelector("span:last-child").textContent = text;
    }

    function renderFiles(files) {
      filesEl.innerHTML = "";
      emptyEl.style.display = files.length ? "none" : "grid";
      for (const file of files) {
        const row = document.createElement("li");
        row.className = "file-row";
        row.innerHTML = `<span class="file-name" title="${escapeHtml(file.path)}">${escapeHtml(file.name)}</span><span class="file-ext">${escapeHtml(file.ext)}</span><button class="remove-file" type="button" title="Remove scan" aria-label="Remove ${escapeHtml(file.name)}" data-id="${escapeHtml(file.id)}">&times;</button>`;
        if (file.details) {
          const detail = document.createElement("span");
          detail.className = "scan-details";
          detail.textContent = file.details;
          row.appendChild(detail);
        }
        filesEl.appendChild(row);
      }
      runBtn.disabled = files.length === 0;
      syncInputPanelHeight();
    }

    function syncInputPanelHeight() {
      if (window.matchMedia("(max-width: 900px)").matches) {
        inputPanelEl.style.height = "";
        return;
      }
      const height = Math.round(paramsPanelEl.getBoundingClientRect().height);
      inputPanelEl.style.height = `${height}px`;
    }

    function renderOutputFolder(path) {
      outputFolderEl.value = path || "Default: project folder";
      outputFolderEl.title = path || "";
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    async function postJson(url, body = {}) {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Request failed");
      return data;
    }

    async function copyText(value) {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(value);
        return;
      }
      const textArea = document.createElement("textarea");
      textArea.value = value;
      textArea.style.position = "fixed";
      textArea.style.left = "-9999px";
      document.body.appendChild(textArea);
      textArea.focus();
      textArea.select();
      document.execCommand("copy");
      textArea.remove();
    }

    async function refreshFiles() {
      const response = await fetch("/api/files");
      const data = await response.json();
      renderFiles(data.files || []);
    }

    function getParams() {
      const form = document.getElementById("params");
      const data = new FormData(form);
      return {
        method: String(data.get("method") || "neural"),
        experiment_name: String(data.get("experiment_name") || "experiment"),
        num_endmembers: Number(data.get("num_endmembers") || 10),
        epochs: Number(data.get("epochs") || 5),
        batch_size: Number(data.get("batch_size") || 32),
        learning_rate: Number(data.get("learning_rate") || 0.001),
        loss: String(data.get("loss") || "MSE_SAD"),
        seed: Number(data.get("seed") || 42),
        vca_init: data.has("vca_init"),
        max_vca_spectra: Number(data.get("max_vca_spectra") || 100000),
        plot_quality: String(data.get("plot_quality") || "preview"),
        learning_rate_decay: data.has("learning_rate_decay"),
        skip_preprocessing: data.has("skip_preprocessing"),
        preprocessing_settings: { ...preprocessingSettings },
        skip_pca: !data.has("include_pca"),
        save_raw: data.has("save_raw"),
        save_preprocessed: data.has("save_preprocessed")
      };
    }

    async function pollStatus() {
      const response = await fetch("/api/status");
      const data = await response.json();
      if (data.running && data.method) methodEl.value = data.method;
      const nearBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 40;
      logEl.textContent = data.logs || "";
      if (nearBottom) logEl.scrollTop = logEl.scrollHeight;
      running = data.running;
      usingModel = Boolean(data.model_path);
      modelEndmembers = data.model_endmembers;
      runBtn.disabled = data.running || data.file_count === 0;
      selectBtn.disabled = data.running;
      selectModelBtn.disabled = data.running;
      clearModelBtn.disabled = data.running;
      clearBtn.disabled = data.running;
      selectOutputBtn.disabled = data.running;
      clearOutputBtn.disabled = data.running;
      copyLogBtn.disabled = !data.logs;
      filesEl.querySelectorAll(".remove-file").forEach((control) => {
        control.disabled = data.running;
      });
      renderOutputFolder(data.output_parent_dir);
      trainedModelEl.value = data.model_path || "";
      trainedModelEl.title = data.model_path || "";
      document.querySelectorAll('#params input:not([readonly]), #params select').forEach((input) => {
        input.disabled = data.running;
      });
      syncPreprocessingOptions();
      const progress = data.progress || {};
      progressTextEl.textContent = progress.message || "";
      progressEl.hidden = !data.running;
      if (progress.total) {
        progressEl.max = progress.total;
        progressEl.value = progress.current || 0;
      } else {
        progressEl.removeAttribute("value");
      }

      if (data.running) {
        setStatus("Running", "running");
        if (!pollTimer) pollTimer = setInterval(() => pollStatus().catch(showError), 1000);
      } else if (data.status === "done") {
        setStatus("Done", "done");
        resultEl.innerHTML = data.output_dir
          ? `<button id="openOutput" class="result-action" type="button">Open Results Folder</button><span>${escapeHtml(data.output_dir)}</span>`
          : "";
        clearInterval(pollTimer);
        pollTimer = null;
      } else if (data.status === "error") {
        setStatus("Error", "error");
        resultEl.textContent = data.error || "";
        clearInterval(pollTimer);
        pollTimer = null;
      } else {
        setStatus("Idle");
        resultEl.textContent = "";
      }
    }

    selectBtn.addEventListener("click", async () => {
      try {
        setStatus("Selecting");
        const data = await postJson("/api/select-files");
        renderFiles(data.files || []);
        await pollStatus();
        setStatus("Idle");
      } catch (error) {
        setStatus("Error", "error");
        resultEl.textContent = error.message;
      }
    });

    function showError(error) {
      setStatus("Error", "error");
      resultEl.textContent = error.message;
    }

    selectModelBtn.addEventListener("click", async () => {
      try {
        await postJson("/api/select-model");
        await pollStatus();
      } catch (error) { showError(error); }
    });
    clearModelBtn.addEventListener("click", async () => {
      try {
        await postJson("/api/clear-model");
        await pollStatus();
      } catch (error) { showError(error); }
    });

    clearBtn.addEventListener("click", async () => {
      await postJson("/api/clear-files");
      await refreshFiles();
      resultEl.textContent = "";
      await pollStatus();
    });

    filesEl.addEventListener("click", async (event) => {
      const button = event.target.closest(".remove-file");
      if (!button) return;
      await postJson("/api/remove-file", { id: button.dataset.id });
      await refreshFiles();
      resultEl.textContent = "";
      await pollStatus();
    });

    selectOutputBtn.addEventListener("click", async () => {
      try {
        setStatus("Selecting");
        const data = await postJson("/api/select-output-folder");
        renderOutputFolder(data.output_parent_dir);
        setStatus("Idle");
      } catch (error) {
        setStatus("Error", "error");
        resultEl.textContent = error.message;
      }
    });

    clearOutputBtn.addEventListener("click", async () => {
      const data = await postJson("/api/clear-output-folder");
      renderOutputFolder(data.output_parent_dir);
    });

    copyLogBtn.addEventListener("click", async () => {
      if (!logEl.textContent) return;
      await copyText(logEl.textContent);
      copyLogBtn.classList.add("copied");
      window.setTimeout(() => copyLogBtn.classList.remove("copied"), 900);
    });

    resultEl.addEventListener("click", async (event) => {
      if (!event.target.closest("#openOutput")) return;
      try {
        await postJson("/api/open-output-folder");
      } catch (error) {
        resultEl.textContent = error.message;
      }
    });

    runBtn.addEventListener("click", async () => {
      syncPreprocessingOptions();
      if (!document.getElementById("params").reportValidity()) return;
      try {
        resultEl.textContent = "";
        logEl.textContent = "Starting analysis...";
        const params = getParams();
        runBtn.disabled = true;
        await postJson("/api/run", params);
        setStatus("Running", "running");
        await pollStatus();
      } catch (error) {
        setStatus("Error", "error");
        resultEl.textContent = error.message;
        runBtn.disabled = false;
      }
    });

    syncPreprocessingOptions();
    refreshFiles();
    pollStatus().catch(showError);
    syncInputPanelHeight();
    window.addEventListener("resize", syncInputPanelHeight);
    advancedEl.addEventListener("toggle", () => {
      window.requestAnimationFrame(syncInputPanelHeight);
    });
  </script>
</body>
</html>
""".replace("__PREPROCESSING_DEFAULTS__", json.dumps(DEFAULT_PREPROCESSING_SETTINGS))


class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.selected_files = []
        self.output_parent_dir = None
        self.status = "idle"
        self.logs = ""
        self.output_dir = None
        self.error = None
        self.progress = {}
        self.model_path = None
        self.model_endmembers = None
        self.method = "neural"
        self.dialog_requests = queue.Queue()

    def selected_file_payload(self):
        with self.lock:
            return [dict(scan) for scan in self.selected_files]

    def append_log(self, text):
        if not text:
            return
        with self.lock:
            self.logs += text
            output_dir = self.output_dir
        if output_dir:
            with open(Path(output_dir) / "run_log.txt", "a", encoding="utf-8") as log:
                log.write(text)

    def update_progress(self, message, current=None, total=None, *, output_dir=None):
        with self.lock:
            self.progress = {"message": message, "current": current, "total": total}
            if output_dir:
                self.output_dir = output_dir
                (Path(output_dir) / "run_log.txt").write_text(self.logs, encoding="utf-8")


class LogWriter:
    def __init__(self, state):
        self.state = state

    def write(self, text):
        self.state.append_log(text)
        return len(text)

    def flush(self):
        return None

    def close(self):
        return None


def _json_response(handler, payload, status=200):
    body = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _html_response(handler, body):
    encoded = body.encode("utf-8")
    handler.send_response(200)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(encoded)))
    handler.end_headers()
    handler.wfile.write(encoded)


def _read_json(handler):
    length = int(handler.headers.get("Content-Length", "0"))
    if length == 0:
        return {}
    return json.loads(handler.rfile.read(length).decode("utf-8"))


def _as_int(value, default, minimum=None):
    if value is None or value == "":
        return default
    try:
        result = int(value)
        if float(value) != result:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Expected a whole number, received {value!r}.") from None
    if minimum is not None:
        if result < minimum:
            raise ValueError(f"Enter a whole number of at least {minimum}.")
    return result


def _as_float(value, default, minimum=None):
    if value is None or value == "":
        return default
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Expected a number, received {value!r}.") from None
    if minimum is not None:
        if result < minimum:
            raise ValueError(f"Enter a number of at least {minimum}.")
    return result


def _safe_experiment_name(value):
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value.strip())
    return cleaned or "experiment"


def _make_args(params, inputs, output_parent_dir, model_path=None):
    method = params.get("method", "neural")
    if method not in {"neural", "vca-nnls"}:
        raise ValueError("Select Neural network or VCA + NNLS.")
    neural = method == "neural"
    model_path = model_path if neural else None
    loss = params.get("loss", "MSE_SAD") if neural else "MSE_SAD"
    if loss not in {"MSE", "SAD", "MSE_SAD", "COSINE"}:
        raise ValueError("Select a supported loss function.")
    input_scans = [dict(value) if isinstance(value, dict) else {"path": str(value)} for value in inputs]

    args = SimpleNamespace(
        method=method,
        inputs=list(dict.fromkeys(scan["path"] for scan in input_scans)),
        input_scans=input_scans,
        axis=None,
        output_dir=str(output_parent_dir) if output_parent_dir else None,
        experiment_name=_safe_experiment_name(str(params.get("experiment_name", "experiment"))),
        num_endmembers=_as_int(params.get("num_endmembers"), 10, minimum=1),
        epochs=_as_int(params.get("epochs"), 5, minimum=1) if neural else 5,
        batch_size=_as_int(params.get("batch_size"), 32, minimum=1) if neural else 32,
        learning_rate=_as_float(params.get("learning_rate"), 0.001, minimum=0.0) if neural else 0.001,
        loss=loss,
        seed=_as_int(params.get("seed"), 42),
        vca_init=bool(params.get("vca_init", True)) if neural else True,
        max_vca_spectra=_as_int(params.get("max_vca_spectra"), 100_000, minimum=1),
        use_bias=False,
        learning_rate_decay=bool(params.get("learning_rate_decay", True)),
        skip_preprocessing=bool(params.get("skip_preprocessing", False)),
        preprocessing_settings=params.get("preprocessing_settings"),
        skip_pca=bool(params.get("skip_pca", True)),
        verbose=0,
        save_raw=bool(params.get("save_raw", False)),
        save_preprocessed=bool(params.get("save_preprocessed", False)),
        inference_batch_size=256,
        plot_quality=params.get("plot_quality", "preview"),
        recursive=False,
        file_pattern="*",
        model=str(model_path) if model_path else None,
    )
    if model_path:
        config = analyse._read_model_config(model_path)
        args.num_endmembers = config["num_endmembers"]
        args.use_bias = config["use_bias"]
    analyse._validate_options(args)
    return args


def _run_analysis(state, params):
    with state.lock:
        inputs = list(state.selected_files)
        output_parent_dir = state.output_parent_dir
        model_path = state.model_path
        state.method = params.get("method", "neural")
        state.status = "running"
        file_count = len(inputs)
        state.logs = f"Analyzing {file_count} scan{'s' if file_count != 1 else ''}.\n"
        state.output_dir = None
        state.error = None
        state.progress = {"message": "Starting analysis..."}

    writer = LogWriter(state)
    try:
        args = _make_args(params, inputs, output_parent_dir, model_path)
        with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
            output_dir = analyse.run(args, progress=state.update_progress)
        with state.lock:
            state.status = "done"
            state.output_dir = str(output_dir)
    except Exception as exc:
        with state.lock:
            state.status = "error"
            state.error = str(exc)
        state.append_log("\n")
        state.append_log(traceback.format_exc())


def _request_files_from_dialog(state):
    response = queue.Queue(maxsize=1)
    state.dialog_requests.put({"kind": "files", "response": response})
    paths = response.get() or []
    if not paths:
        with state.lock:
            state.status = "idle"
            state.error = None
        return state.selected_file_payload()

    return _add_selected_files(state, paths)


def _add_selected_files(state, paths):
    scans = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if path.is_file() and path.suffix.lower() in SUPPORTED_GUI_EXTENSIONS:
            if path.suffix.lower() in LEICA_EXTENSIONS:
                from src.leica import list_scans
                for scan in list_scans(path):
                    layers = range(scan["shape"][2]) if len(scan["shape"]) == 3 else [None]
                    for z_index in layers:
                        name = scan["name"]
                        if z_index is not None:
                            name += f" — Z {z_index + 1}/{scan['shape'][2]}"
                        shape = " × ".join(map(str, scan["shape"][:2]))
                        low, high = scan["range"]
                        scans.append({
                            "id": json.dumps([str(path), scan["id"], z_index]),
                            "path": str(path), "name": name,
                            "ext": path.suffix.lower().lstrip("."),
                            "series": scan["id"], "scan_name": scan["name"], "z_index": z_index,
                            "details": f"{path.name} · {shape} · {scan['bands']} bands · {low:.0f}–{high:.0f} cm⁻¹",
                        })
            else:
                scans.append({"id": str(path), "path": str(path), "name": path.name,
                              "ext": path.suffix.lower().lstrip(".")})
    if paths and not scans:
        raise ValueError("Select supported Raman files (.mat, .pkl, .wdf, Leica .lif, or .ome.tiff).")
    with state.lock:
        existing = {scan["id"] for scan in state.selected_files}
        for scan in scans:
            if scan["id"] not in existing:
                state.selected_files.append(scan)
                existing.add(scan["id"])
        state.status = "idle"
        state.error = None
        state.output_dir = None
        state.progress = {}
    return state.selected_file_payload()


def _request_model_from_dialog(state):
    response = queue.Queue(maxsize=1)
    state.dialog_requests.put({"kind": "model", "response": response})
    path = response.get()
    if path:
        config = analyse._read_model_config(path)
        with state.lock:
            state.model_path = Path(path).expanduser().resolve()
            state.model_endmembers = config["num_endmembers"]
    with state.lock:
        state.status = "idle"


def _request_output_folder_from_dialog(state):
    response = queue.Queue(maxsize=1)
    state.dialog_requests.put({"kind": "output_folder", "response": response})
    path = response.get()
    with state.lock:
        if path:
            state.output_parent_dir = Path(path).expanduser().resolve()
        state.status = "idle"
        state.error = None
        selected = str(state.output_parent_dir) if state.output_parent_dir else None
    return selected


def _osascript(script):
    try:
        result = subprocess.run(
            ["osascript", "-e", script],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError:
        return None
    return result.stdout.strip()


def _select_files_macos():
    script = """
set selectedFiles to choose file with prompt "Select Raman files" of type {"mat", "pkl", "wdf", "lif", "tif", "tiff"} with multiple selections allowed
set outputPaths to ""
repeat with selectedFile in selectedFiles
    set outputPaths to outputPaths & POSIX path of selectedFile & linefeed
end repeat
return outputPaths
"""
    output = _osascript(script)
    return output.splitlines() if output else []


def _select_output_folder_macos():
    script = 'return POSIX path of (choose folder with prompt "Select output folder")'
    return _osascript(script)


def _open_folder(path):
    folder = Path(path)
    if not folder.exists():
        raise FileNotFoundError(f"Output folder not found: {folder}")

    system = platform.system()
    if system == "Darwin":
        subprocess.Popen(["open", str(folder)])
        return
    if system == "Windows":
        os.startfile(str(folder))  # type: ignore[attr-defined]
        return

    for opener in (["xdg-open", str(folder)], ["gio", "open", str(folder)], ["kde-open", str(folder)]):
        try:
            subprocess.Popen(opener)
            return
        except FileNotFoundError:
            continue
    raise RuntimeError("No system folder opener was found.")


def make_handler(state):
    class GuiHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return None

        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                _html_response(self, HTML)
                return
            if path == "/api/files":
                _json_response(self, {"files": state.selected_file_payload()})
                return
            if path == "/api/status":
                with state.lock:
                    _json_response(self, {
                        "status": state.status,
                        "running": state.status == "running",
                        "logs": state.logs,
                        "output_dir": state.output_dir,
                        "output_parent_dir": str(state.output_parent_dir) if state.output_parent_dir else None,
                        "error": state.error,
                        "file_count": len(state.selected_files),
                        "progress": state.progress,
                        "model_path": str(state.model_path) if state.model_path else None,
                        "model_endmembers": state.model_endmembers,
                        "method": state.method,
                    })
                return
            _json_response(self, {"error": "Not found"}, status=404)

        def do_POST(self):
            path = urlparse(self.path).path
            try:
                if path in {"/api/select-model", "/api/clear-model"}:
                    _read_json(self)
                    with state.lock:
                        if state.status in {"running", "selecting"}:
                            _json_response(self, {"error": "Please wait for the current operation to finish."}, status=409)
                            return
                        state.status = "selecting"
                    if path == "/api/select-model":
                        _request_model_from_dialog(state)
                        _json_response(self, {"ok": True})
                    else:
                        with state.lock:
                            state.model_path = state.model_endmembers = None
                            state.status = "idle"
                        _json_response(self, {"ok": True})
                    return

                if path == "/api/select-files":
                    with state.lock:
                        if state.status in {"running", "selecting"}:
                            _json_response(self, {"error": "Analysis is already running."}, status=409)
                            return
                        state.status = "selecting"
                    files = _request_files_from_dialog(state)
                    _json_response(self, {"files": files})
                    return

                if path == "/api/select-output-folder":
                    with state.lock:
                        if state.status in {"running", "selecting"}:
                            _json_response(self, {"error": "Analysis is already running."}, status=409)
                            return
                        state.status = "selecting"
                    output_parent_dir = _request_output_folder_from_dialog(state)
                    _json_response(self, {"output_parent_dir": output_parent_dir})
                    return

                if path == "/api/clear-output-folder":
                    with state.lock:
                        if state.status == "running":
                            _json_response(self, {"error": "Analysis is already running."}, status=409)
                            return
                        state.output_parent_dir = None
                        state.status = "idle"
                    _json_response(self, {"output_parent_dir": None})
                    return

                if path == "/api/open-output-folder":
                    with state.lock:
                        output_dir = state.output_dir
                    if not output_dir:
                        _json_response(self, {"error": "No results folder is available yet."}, status=400)
                        return
                    _open_folder(output_dir)
                    _json_response(self, {"ok": True})
                    return

                if path == "/api/clear-files":
                    with state.lock:
                        if state.status == "running":
                            _json_response(self, {"error": "Analysis is already running."}, status=409)
                            return
                        state.selected_files = []
                        state.logs = ""
                        state.output_dir = None
                        state.error = None
                        state.status = "idle"
                        state.progress = {}
                    _json_response(self, {"files": []})
                    return

                if path == "/api/remove-file":
                    body = _read_json(self)
                    scan_id = body.get("id")
                    if not scan_id:
                        _json_response(self, {"error": "Missing scan identifier."}, status=400)
                        return
                    with state.lock:
                        if state.status == "running":
                            _json_response(self, {"error": "Analysis is already running."}, status=409)
                            return
                        state.selected_files = [
                            selected
                            for selected in state.selected_files
                            if selected["id"] != scan_id
                        ]
                        state.logs = ""
                        state.output_dir = None
                        state.error = None
                        state.status = "idle"
                        state.progress = {}
                    _json_response(self, {"files": state.selected_file_payload()})
                    return

                if path == "/api/run":
                    params = _read_json(self)
                    with state.lock:
                        if state.status in {"running", "selecting"}:
                            _json_response(self, {"error": "Analysis is already running."}, status=409)
                            return
                        if not state.selected_files:
                            _json_response(self, {"error": "Select at least one Raman scan."}, status=400)
                            return
                        _make_args(params, state.selected_files, state.output_parent_dir, state.model_path)
                        state.status = "running"
                    thread = threading.Thread(target=_run_analysis, args=(state, params), daemon=True)
                    thread.start()
                    _json_response(self, {"status": "running"})
                    return

                _json_response(self, {"error": "Not found"}, status=404)
            except ValueError as exc:
                with state.lock:
                    if state.status == "selecting":
                        state.status = "idle"
                _json_response(self, {"error": str(exc)}, status=400)
            except Exception as exc:
                with state.lock:
                    if state.status == "selecting":
                        state.status = "idle"
                _json_response(self, {"error": str(exc)}, status=500)

    return GuiHandler


def run_dialog_loop(state):
    if platform.system() == "Darwin":
        while True:
            request = state.dialog_requests.get()
            response = request["response"]
            if request["kind"] == "files":
                response.put(_select_files_macos())
            elif request["kind"] == "output_folder":
                response.put(_select_output_folder_macos())
            elif request["kind"] == "model":
                response.put(_osascript('return POSIX path of (choose file with prompt "Select model.weights.h5" of type {"h5"})'))
            else:
                response.put(None)

    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception as exc:
        raise RuntimeError("tkinter is required for the native file picker.") from exc

    while True:
        request = state.dialog_requests.get()
        root = tk.Tk()
        root.withdraw()
        root.update_idletasks()

        try:
            response = request["response"]
            if request["kind"] == "files":
                paths = filedialog.askopenfilenames(
                    parent=root,
                    title="Select Raman files",
                    filetypes=[
                        ("Supported Raman files", "*.mat *.pkl *.wdf *.lif *.ome.tif *.ome.tiff"),
                        ("WITec MATLAB files", "*.mat"),
                        ("RamanSPy files", "*.pkl"),
                        ("Renishaw WDF files", "*.wdf"),
                        ("Leica LIF files", "*.lif"),
                        ("Leica OME-TIFF files", "*.ome.tif *.ome.tiff"),
                        ("All files", "*.*"),
                    ],
                )
                response.put(list(paths))
            elif request["kind"] == "output_folder":
                path = filedialog.askdirectory(
                    parent=root,
                    title="Select output folder",
                    mustexist=True,
                )
                response.put(path)
            elif request["kind"] == "model":
                response.put(filedialog.askopenfilename(parent=root, title="Select model.weights.h5", filetypes=[("Model weights", "*.weights.h5")]))
            else:
                response.put(None)
        except Exception:
            request["response"].put(None)
        finally:
            root.withdraw()
            root.destroy()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the local HTML interface.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically.")
    return parser.parse_args(argv)


def _create_server(host, preferred_port, handler):
    for port in range(preferred_port, preferred_port + 50):
        try:
            return ThreadingHTTPServer((host, port), handler), port
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    raise OSError(f"No free port found from {preferred_port} to {preferred_port + 49}.")


def main(argv=None):
    args = parse_args(argv)
    state = AppState()

    server, port = _create_server(args.host, args.port, make_handler(state))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    url = f"http://{html.escape(args.host)}:{port}"
    print(f"GUI running at {url}")
    if port != args.port:
        print(f"Port {args.port} was busy, so the GUI is using port {port}.")
    print("Press Ctrl+C to stop.")

    if not args.no_open:
        webbrowser.open(url)

    try:
        run_dialog_loop(state)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        time.sleep(0.1)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
