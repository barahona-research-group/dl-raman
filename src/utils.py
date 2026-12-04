import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tifffile import tifffile
import ramanspy as rp
from sklearn.decomposition import PCA


def set_seed(seed=None):
    # Set seeds for reproducibility
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.keras.utils.set_random_seed(seed)
    except AttributeError:
        pass
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def save_rp_object(spectral_container, caption, *, folder=None):
    if folder is not None:
        os.makedirs(folder, exist_ok=True)
        caption = os.path.join(folder, caption)
    
    spectral_container.save(f'{caption}_rp_spectral_container.pkl')
    
    np.save(f'{caption}_spectral_data.npy', spectral_container.spectral_data)

    if spectral_container.spectral_data.ndim >= 2:
        spectral_data = np.moveaxis(np.copy(spectral_container.spectral_data), -1, 0)
        spectral_data = np.moveaxis(spectral_data, -1, 0) if len(spectral_data.shape) > 3 else spectral_data # TZCYX order
        tifffile.imwrite(f'{caption}_spectral_data.tiff', spectral_data)
    
    np.savetxt(f'{caption}_spectral_axis.txt', spectral_container.spectral_axis)


def save_results(abundance_maps, endmembers, x_axis, *, save_to, save_shared=True):
    os.makedirs(save_to, exist_ok=True)
    
    if save_shared:
        np.savetxt(os.path.join(save_to, 'wavenumber_axis.txt'), x_axis)
        np.savetxt(os.path.join(save_to, 'endmembers.txt'), endmembers)

    # save abundances
    abundance_array = np.asarray(abundance_maps)
    abundance_array = np.moveaxis(abundance_array, -1, 0) if len(abundance_array.shape) > 3 else abundance_array # TZCYX order
    tifffile.imwrite(os.path.join(save_to, 'abundances.tiff'), abundance_array)


def plot_results(abundance_maps, endmembers, spectral_axis, *, cmap='gray', save_to=None, show_plot=True, dpi=600, include_endmembers=True):
    abundance_array = np.asarray(abundance_maps)

    if len(abundance_array.shape) == 3:
        abundance_array = abundance_array[..., np.newaxis]

    # Plot the abundance maps
    fig, axs = plt.subplots(abundance_array.shape[-1], len(endmembers), figsize=(1.75 * len(endmembers), 2*abundance_array.shape[-1]), sharey=True, squeeze=False)
    for j in range(abundance_array.shape[-1]):
        for i, ax in enumerate(axs[j]):
            ax.imshow(abundance_array[i, :, :, j], cmap=cmap)
            ax.set_axis_off()
    
    if save_to is not None:
        os.makedirs(save_to, exist_ok=True)
        fig.savefig(os.path.join(save_to, 'abundances.png'), dpi=dpi)
        
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    if include_endmembers:
        plot_endmembers(endmembers, spectral_axis, save_to=save_to, show_plot=show_plot, dpi=dpi)


def plot_endmembers(endmembers, spectral_axis, *, save_to=None, show_plot=False, dpi=150):
    endmember_array = [rp.Spectrum(endmember, spectral_axis) for endmember in endmembers]
    ax = rp.plot.spectra(endmember_array, title='Endmembers', color='gray', plot_type='single stacked')
    
    if save_to is not None:
        os.makedirs(save_to, exist_ok=True)
        ax.get_figure().savefig(os.path.join(save_to, 'endmembers.png'), dpi=dpi)
        
    endmember_fig = ax.get_figure()
    if show_plot:
        plt.show()
    else:
        plt.close(endmember_fig)


def pca_explained_variance_plot(data, n_components=None, save_path=None, show_plot=True):
    """
    Performs PCA on a 2D data matrix and produces an explained variance plot.
    
    Parameters
    ----------
    data : array-like, shape (n_samples, n_features)
        Input data matrix where rows correspond to samples and columns to features.
    n_components : int or None, optional (default=None)
        Number of principal components to compute. If None or larger than the number of features,
        all components are computed.
    save_path : str or None, optional (default=None)
        File path where the plot image will be saved (e.g., 'fig1.png'). If None, the plot is not saved.
    show_plot : bool, optional (default=True)
        If True, displays the plot. If False, the figure is closed after saving.
    
    Returns
    -------
    pca : sklearn.decomposition.PCA object
        The fitted PCA object.
    explained_variance_ratio : ndarray, shape (n_components,)
        Percentage of variance explained by each selected principal component.
    """
    # Determine the number of components to use
    n_samples, n_features = data.shape
    max_components = min(n_samples, n_features)
    if n_components is None or n_components > max_components:
        n_components = max_components

    # Perform PCA (assuming the data is already centered/scaled as needed)
    pca = PCA(n_components=n_components)
    pca.fit(data)
    explained_variance_ratio = pca.explained_variance_ratio_

    if save_path is None and not show_plot:
        return pca, explained_variance_ratio

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 6))
    components = np.arange(1, n_components + 1)
    variance_percentage = explained_variance_ratio * 100  # Convert to percentage

    # Create a bar plot for the explained variance
    bars = ax.bar(components, variance_percentage, color='skyblue', edgecolor='black')

    # Set axes labels and title with appropriate font sizes and padding
    ax.set_xlabel('Principal Component', fontsize=16)
    ax.set_ylabel('Explained Variance (%)', fontsize=16)
    ax.set_title('Explained Variance by Principal Component', fontsize=18, pad=15)
    ax.set_xticks(components)
    ax.set_ylim(0, variance_percentage.max() * 1.1)  # Add some headroom above the highest bar

    # Optionally annotate each bar with its percentage value
    for comp, var in zip(components, variance_percentage):
        ax.text(comp, var + variance_percentage.max() * 0.01, f"{var:.2f}%", 
                ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    
    # Save the plot if a save path is provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    # Show or close the plot based on the user's preference
    if show_plot:
        plt.show()
    else:
        plt.close(fig)
    
    return pca, explained_variance_ratio
