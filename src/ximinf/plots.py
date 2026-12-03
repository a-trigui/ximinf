from astropy.cosmology import Planck18
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from getdist import plots, MCSamples
from scipy import stats
from pathlib import Path
import os

from ximinf import cosmo_helper as ch

BLUE = '#1F487E'
RED = '#A31621'
GOLD = '#C9A227'
BEIGE = 'beige'

GREEN = '#687444'
PURPLE = '#5E4983'

styles = {
    "NRE":        {"color": RED, "filled": True},
    "Standax":    {"color": GOLD, "filled": False},
    "MLE": {"color": BLUE, "filled": False},
}

param_labels = {
    "mabs": r"\Delta \mu",
    "offset": r"\Delta \mu",
    "alpha": r"\alpha",
    "beta": r"\beta",
    "gamma": r"\gamma",
    "sigma_int": r"\sigma_{int}"
}

def _save_fig(fig, sim_path, file_name, ext=".pdf"):
    """
    Save a figure under the standard ``{sim_path}/Images/{file_name}{ext}``
    location, creating the directory if needed.
    """
    out_dir = Path(sim_path) / "Images"
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_dir / f"{file_name}{ext}")


def apply_default_settings():
    """
    Apply default Matplotlib rcParams styling settings for plotting.

    Updates font sizes, label sizes, tick parameters, and legend fonts.
    """
    plt.rcParams.update({
    "font.size": 12,          # General font size
    "axes.labelsize": 14,     # x/y axis labels
    "axes.titlesize": 16,     # Title
    "xtick.labelsize": 12,    # x tick labels
    "ytick.labelsize": 12,    # y tick labels
    "legend.fontsize": 12,    # Legend
})

def plot_HD(
    example,
    params,
    default_params,
    N_total,
    survey_name=None,
    n_bins=15,
    cosmo=None,
    sim_path=None,
    file_name="sim_example",
):
    """
    Plot a Hubble diagram and binned Hubble residuals for simulated supernovae.

    Parameters
    ----------
    example : dict
        Simulation data dictionary containing at least ``"z"``, ``"magobs"``,
        and ``"c"``.
    params : dict
        Cosmological and standardization parameters containing ``"mabs"``,
        ``"alpha"``, and ``"beta"``.
    default_params : dict
        Default parameter dictionary containing baseline survey cut values.
    N_total : int
        Total number of simulated supernovae prior to selection cuts.
    survey_name : str, optional
        Name of the survey (e.g. ``"ZTF"``) to display selection cut curves.
        If ``None``, no survey selection function is overlaid.
    n_bins : int, optional
        Number of quantile redshift bins used for calculating binned residuals.
        Default is 15.
    cosmo : dict, optional
        Canonical cosmology dictionary (e.g. from
        :func:`ximinf.cosmo_helper.get_canonical`) used for the reference
        distance-modulus curve. If ``None``, astropy's ``Planck18`` is used.
        Default is ``None``.
    sim_path : str or pathlib.Path, optional
        Simulation run directory. If given, the figure is saved through
        :func:`_save_fig` to ``{sim_path}/Images/{file_name}.pdf``. If
        ``None``, the plot is displayed but not saved. Default is ``None``.
    file_name : str, optional
        Filename (without extension) used when saving via ``sim_path``.
        Default is ``"sim_example"``.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Created figure object.
    axes : tuple of matplotlib.axes.Axes
        Tuple of ``(ax1, ax2)`` corresponding to the Hubble diagram and residual
        axes.
    """
    # ============================================
    # Simulation parameters
    # ============================================

    mabs = params['mabs']
    beta = params['beta']
    alpha = params['alpha']

    # ============================================
    # Data from simulation
    # ============================================

    z = np.asarray(example['z'])
    magobs = np.asarray(example['magobs'])
    c = np.asarray(example['c'])

    # ============================================
    # Apply selection
    # ============================================

    mask = magobs > 0

    z = z[mask]
    magobs = magobs[mask]
    c = c[mask]

    # ============================================
    # Number of SNe
    # ============================================

    N_sne_selected = len(z)

    # If N_total is the number before selection
    N_sne = N_total

    # ============================================
    # Fiducial cosmology distance modulus
    # ============================================

    ref_cosmo = Planck18 if cosmo is None else ch.to_astropy(cosmo)

    mu_th = ref_cosmo.distmod(z).value

    # ============================================
    # Raw Hubble residuals
    # ============================================

    residuals = magobs - mu_th - mabs

    # ============================================
    # Equal-count (quantile) binning
    # ============================================

    mask_finite = (
        np.isfinite(z)
        & np.isfinite(residuals)
    )

    z_clean = z[mask_finite]
    res_clean = residuals[mask_finite]

    # Quantile bins
    bins = np.quantile(
        z_clean,
        np.linspace(0, 1, n_bins + 1)
    )

    bins = np.unique(bins)

    bin_idx = np.digitize(z_clean, bins) - 1

    z_bin = []
    res_bin = []
    res_err = []

    for i in range(len(bins) - 1):

        mask_bin = bin_idx == i

        if np.sum(mask_bin) == 0:
            continue

        z_i = z_clean[mask_bin]
        r_i = res_clean[mask_bin]

        z_bin.append(np.mean(z_i))
        res_bin.append(np.mean(r_i))
        res_err.append(np.std(r_i) / np.sqrt(len(r_i)))

    z_bin = np.array(z_bin)
    res_bin = np.array(res_bin)
    res_err = np.array(res_err)

    # ============================================
    # Colormap
    # ============================================

    cmap = LinearSegmentedColormap.from_list(
        'custom_red_beige_blue',
        [RED, BEIGE, BLUE]
    )

    norm = TwoSlopeNorm(
        vmin=-0.2,
        vcenter=0.0,
        vmax=0.3
    )

    # ============================================
    # Figure with two panels
    # ============================================

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(6, 8),
        sharex=True,
        gridspec_kw={'height_ratios': [3, 1]}
    )

    # ============================================
    # TOP PANEL: observed magnitudes
    # ============================================

    scatter = ax1.scatter(
        z,
        magobs - mabs,
        c=c,
        cmap=cmap,
        norm=norm,
        edgecolor='none',
        alpha=0.8,
    )

    # ============================================
    # Fiducial cosmology curve
    # ============================================

    z_plot = np.linspace(
        z.min(),
        z.max(),
        1000
    )

    mu_plot = ref_cosmo.distmod(z_plot).value

    ax1.plot(
        z_plot,
        mu_plot,
        color='black',
        linestyle='--',
        linewidth=1.5,
        label='Planck18' if cosmo is None else 'cosmo'
    )

    # ============================================
    # Low-z selection cut
    # ============================================

    if survey_name is not None:

        if f'cut_loc_{survey_name}' not in params:
            cut_loc = default_params[f'cut_loc_{survey_name}']
        else:
            cut_loc = params[f'cut_loc_{survey_name}']

        # Convert observed-magnitude cut to the quantity
        # plotted on the y-axis: magobs - mabs
        ax1.hlines(
            cut_loc - mabs,
            xmin=z.min(),
            xmax=z.max(),
            colors='grey',
            linestyles='dashed',
            linewidth=1.5,
            label='low-$z$ cut'
        )

    ax1.legend()

    # ============================================
    # Histogram above top panel
    # ============================================

    divider = make_axes_locatable(ax1)

    ax_hist = divider.append_axes(
        "top",
        1.2,
        pad=0.0,
        sharex=ax1
    )

    ax_hist.hist(
        z,
        bins=20,
        color='gray',
        edgecolor='black'
    )

    ax_hist.axis('off')

    # ============================================
    # Inset histogram of colour parameter c
    # ============================================

    color_clean_hist = c[np.isfinite(c)]

    ax_inset = ax1.inset_axes(
        [0.55, 0.2, 0.35, 0.25]
    )

    counts, bins_hist = np.histogram(
        color_clean_hist,
        bins=20
    )

    bin_centers = 0.5 * (
        bins_hist[:-1] + bins_hist[1:]
    )

    bin_colors = cmap(norm(bin_centers))

    ax_inset.bar(
        bins_hist[:-1],
        counts,
        width=bins_hist[1:] - bins_hist[:-1],
        color=bin_colors,
        edgecolor='black'
    )

    ax_inset.set_xlabel(r'Colour $c$')
    ax_inset.set_yticks([])
    ax_inset.set_frame_on(False)

    # ============================================
    # BOTTOM PANEL: residuals
    # ============================================

    ax2.scatter(
        z,
        residuals,
        c=c,
        cmap=cmap,
        norm=norm,
        edgecolor='none',
        alpha=0.4,
        s=10
    )

    # ============================================
    # Binned residuals
    # ============================================

    ax2.errorbar(
        z_bin,
        res_bin,
        yerr=res_err,
        fmt='o',
        color='black',
        markersize=5,
        capsize=3
    )

    # ============================================
    # Reference line
    # ============================================

    ax2.axhline(
        0.0,
        color='black',
        linestyle='--',
        linewidth=1
    )

    # ============================================
    # Labels
    # ============================================

    ax1.set_ylabel(r'$\mu$')
    ax2.set_xlabel(r'Redshift $z$')
    ax2.set_ylabel(r'$\Delta\mu$')

    # ============================================
    # Figure title
    # ============================================

    fig.suptitle(
        rf'$M_{{\rm abs}} = {mabs:.3f}$, '
        rf'$\beta = {beta:.3f}$, '
        rf'$\alpha = {alpha:.3f}$'
        '\n'
        rf'$N_{{\rm SNe}} = {N_sne}$, '
        rf'$N_{{\rm selected}} = {N_sne_selected}$',
        fontsize=12
    )

    # ============================================
    # Layout
    # ============================================

    plt.tight_layout()

    plt.subplots_adjust(
        hspace=0.05,
        top=0.90
    )

    # ============================================
    # Save figure
    # ============================================

    if sim_path is not None:
        _save_fig(fig, sim_path, file_name)

    plt.show()

    # ============================================
    # Diagnostics
    # ============================================

    print('Mean residual:', np.mean(residuals))
    print('Residual scatter:', np.std(residuals))

    return fig, (ax1, ax2)




def plot_residuals(data_filt, params, global_param_names, mask):
    """
    Plot observed magnitude against redshift, color, and stretch with scatter maps.

    Parameters
    ----------
    data_filt : dict
        Filtered observation dictionary containing ``"z"``, ``"magobs"``,
        ``"c"``, and ``"x1"``.
    params : dict
        Dictionary mapping parameter names to numerical values.
    global_param_names : sequence of str
        Parameter names to display in the figure super-title.
    mask : array-like of bool
        Boolean mask of selected supernovae used to print the sample count.
    """
    cmap2 = LinearSegmentedColormap.from_list(
        'custom_green_beige_purple',
        [GREEN, BEIGE, PURPLE]
    )

    cmap3 = LinearSegmentedColormap.from_list(
        'custom_blue_beige_orange',
        [RED, BEIGE, BLUE]
    )

    # Create figure and horizontal subplots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    
    # First subplot: z vs magobs
    axes[0].axhline(0, c='gray', ls='--', zorder=0)
    sc1 = axes[0].scatter( #errorbar
        data_filt['z'],
        data_filt['magobs'],
        # data_filt['magobs_err'],
        # fmt='o',
        color='gray',
        edgecolor='k',
        # markeredgecolor='k',
        # markerfacecolor='gray',
        alpha=0.7,
    )
    axes[0].set_title('Magnitude vs Redshift', fontsize=14)
    axes[0].set_xlabel('Redshift (z)', fontsize=12)
    axes[0].set_ylabel('Observed Magnitude', fontsize=12)
    
    
    # Second subplot: c vs magobs
    axes[1].axhline(0, c='gray', ls='--', zorder=0)
    sc2 = axes[1].scatter(
        data_filt['c'],
        data_filt['magobs'],
        c=data_filt['x1'],
        cmap=cmap2,
        edgecolor='k'
    )
    axes[1].set_title('Magnitude vs Color', fontsize=14)
    axes[1].set_xlabel('Colour (c)', fontsize=12)
    axes[1].set_ylabel('Observed Magnitude', fontsize=12)
    cbar2 = plt.colorbar(sc2, ax=axes[1])
    cbar2.set_label('Stretch x1', fontsize=12)

    # Third subplot: x1 vs magobs
    axes[2].axhline(0, c='gray', ls='--', zorder=0)
    sc3 = axes[2].scatter(
        data_filt['x1'],
        data_filt['magobs'],
        c=data_filt['c'],
        cmap=cmap3,
        edgecolor='k'
    )
    axes[2].set_title('Magnitude vs Stretch', fontsize=14)
    axes[2].set_xlabel('Stretch (x1)', fontsize=12)
    axes[2].set_ylabel('Observed Magnitude', fontsize=12)
    cbar3 = plt.colorbar(sc3, ax=axes[2])
    cbar3.set_label('Colour c', fontsize=12)

    # Construct the title string dynamically
    title_str = ", ".join(
        f"{name} = {value:.2f}"
        for name, value in params.items()
        if name in global_param_names
    )

    fig.suptitle(title_str, fontsize=16)

    print(f"{sum(mask)} supernovae")

    plt.show()


def plot_corner_comparison(
    posterior_dicts,
    truth_dict=None,
    styles=styles,
    methods_to_plot=("NRE", "MLE"),
    contours=(0.68, 0.95),
    param_labels=param_labels,
    save_path=None,
    file_name=None,
    legend_loc="upper right",
    param_limits=None,
    show=True,
):
    """
    Corner plot comparing posteriors from several inference methods.

    Parameters
    ----------
    posterior_dicts : dict[str, dict[str, array-like]]
        {method_name: {param_name: samples}}.
    truth_dict : dict[str, float], optional
        True parameter values, drawn as markers on the parameters shared
        by the selected methods.
    styles : dict[str, dict], optional
        {method_name: {"color": ..., "filled": bool}}. Defaults to
        matplotlib's color cycle with unfilled contours when omitted.
    methods_to_plot : sequence of str
        Methods to display (order = plot order),
        e.g. ["SBI", "Standax", "cosmologix"].
    contours : sequence of float
        Credible levels of the contours.
    save_path : str or None
        Where to export the figure. None to skip saving.
    legend_loc : str
        Legend location.
    show : bool
        Whether to call plt.show().

    Returns
    -------
    g : getdist.plots.GetDistPlotter
    """
    plt.close()

    methods_to_plot = list(methods_to_plot)
    truth_dict = truth_dict or {}

    # Sanity check
    unknown = [m for m in methods_to_plot if m not in posterior_dicts]
    assert not unknown, (
        f"Unknown method(s): {unknown}. Available: {list(posterior_dicts)}"
    )

    # Default styles
    if styles is None:
        cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
        styles = {
            m: {"color": cycle[i % len(cycle)], "filled": False}
            for i, m in enumerate(methods_to_plot)
        }

    # Parameters common to the selected methods only
    common_names = sorted(
        set.intersection(*[set(posterior_dicts[m]) for m in methods_to_plot])
    )
    assert common_names, "The selected methods share no common parameters."

    param_labels = param_labels or {}
    labels_common = [
        param_labels.get(n, n.replace("_", r"\_"))   # fallback: escaped raw name
        for n in common_names
    ]
    markers = {k: v for k, v in truth_dict.items() if k in common_names}

    # Build one MCSamples per selected method
    gd_samples = []
    for m in methods_to_plot:
        samples = np.column_stack([posterior_dicts[m][n] for n in common_names])
        gd = MCSamples(samples=samples, names=common_names, labels=labels_common)
        gd.updateSettings({"contours": list(contours)})
        gd_samples.append(gd)

    # Plot
    g = plots.get_subplot_plotter()
    g.settings.legend_fontsize = 20
    g.settings.axes_labelsize = 20
    g.settings.axes_fontsize = 16
    g.settings.title_limit_fontsize = 14
    g.settings.title_limit_labels = False

    # getdist calls param_limits.get(...) unconditionally, so normalize
    # None -> {} and keep only the limits of the common parameters.
    if param_limits is None:
        param_limits = {}
    else:
        param_limits = {
            name: param_limits[name]
            for name in common_names
            if name in param_limits
        }

    g.triangle_plot(
        gd_samples,
        filled=[styles[m]["filled"] for m in methods_to_plot],
        contour_colors=[styles[m]["color"] for m in methods_to_plot],
        contour_args={"lw": 1.0},
        legend_labels=methods_to_plot,
        legend_loc=legend_loc,
        markers=markers,
        param_limits=param_limits,
        title_limit=1,
    )

    if (save_path is not None) and (file_name is not None):
        g.export(f"{save_path}/Images/{file_name}.pdf")
    if show:
        plt.show()

    return g

def plot_ecp(alphas, ecp, f_vals=None, labels=None, sim_path=None, file_name="tarp"):
    """
    Plot one or several Empirical Coverage Probability (ECP) curves on the same figure.

    Parameters
    ----------
    alphas : array-like or list of array-like
        Credibility levels. Either a single array shared by all curves, or one
        array per curve.
    ecp : array-like or list of array-like
        Empirical coverage probabilities. A single 1D array, or a list of arrays
        (one per curve).
    f_vals : array-like or list of array-like, optional
        Values used for the KS uniformity test (one array per curve if several).
    labels : str or list of str, optional
        Legend label for each curve. Defaults to "ECP" (single) or "ECP 1", "ECP 2", ...
    sim_path : str or pathlib.Path, optional
        If given, the figure is saved to ``{sim_path}/Images/{file_name}.png``.
    file_name : str, optional
        Filename without extension. Default is ``"tarp"``.

    Returns
    -------
    fig, ax
    """
    # --- Normalize inputs to lists of 1D arrays ---
    def as_list(x):
        if x is None:
            return None
        if isinstance(x, np.ndarray) and x.ndim == 1:
            return [x]
        if isinstance(x, np.ndarray) and x.ndim == 2:
            return list(x)
        if isinstance(x, (list, tuple)) and len(x) > 0 and np.ndim(x[0]) == 0:
            return [np.asarray(x)]  # flat list of numbers -> single curve
        return [np.asarray(a) for a in x]

    ecp_list = as_list(ecp)
    n = len(ecp_list)

    alphas_list = as_list(alphas)
    if len(alphas_list) == 1 and n > 1:
        alphas_list = alphas_list * n  # shared alphas for all curves
    if len(alphas_list) != n:
        raise ValueError("`alphas` and `ecp` must contain the same number of curves.")

    f_vals_list = as_list(f_vals)
    if f_vals_list is not None and len(f_vals_list) != n:
        raise ValueError("`f_vals` must contain one array per ECP curve.")

    if labels is None:
        labels = ["ECP"] if n == 1 else [f"ECP {i+1}" for i in range(n)]
    elif isinstance(labels, str):
        labels = [labels]
    if len(labels) != n:
        raise ValueError("`labels` must have one entry per curve.")

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(8, 6))
    palette = [BLUE, RED, GOLD, GREEN, PURPLE]

    for i, (a, e, lab) in enumerate(zip(alphas_list, ecp_list, labels)):
        if f_vals_list is not None:
            p_value = stats.kstest(f_vals_list[i], "uniform").pvalue
            lab = f"{lab} (KS p-value = {100*p_value:.1f} %)"
        color = palette[i % len(palette)]
        ax.plot(1 - a, e, 'o:', ms=6, c=color, alpha=0.6, label=lab)

    ax.plot([0, 1], [0, 1], '-', lw=1, c=BLUE, label='Ideal')

    ax.set_xlabel("Credibility")
    ax.set_ylabel("Coverage")
    ax.grid(True, linestyle=':')
    ax.legend()
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout()

    if sim_path is not None:
        _save_fig(fig, sim_path, file_name)
    plt.show()
    return fig, ax

def plot_posterior_traces(
    post_unnormed,
    global_param_names,
    n_cols=3,
    figsize_per_col=(4, 3),
    styles=styles,
    param_labels=param_labels,
    method=None,
    save_path=None,
    file_name=None,
    show=True,
):
    """
    Plot posterior samples as a trace for each parameter.

    Parameters
    ----------
    post_unnormed : array-like, shape (n_samples, n_params)
        Posterior samples.
    global_param_names : sequence of str
        Parameter names, ordered according to the sample columns.
    n_cols : int
        Number of subplot columns.
    figsize_per_col : tuple of float
        Width and height scaling per column and row, respectively.
    save_path : str or None
        Path to save the figure. None skips saving.
    show : bool
        Whether to display the figure.

    Returns
    -------
    fig : matplotlib.figure.Figure
    axes : numpy.ndarray
        Flattened array of active subplot axes.
    """
    param_labels = param_labels or {}

    labels_common = [
        param_labels.get(n, n.replace("_", r"\_"))
        for n in global_param_names
    ]
    
    post_unnormed = np.asarray(post_unnormed)
    n_samples, n_params = post_unnormed.shape

    assert len(global_param_names) == n_params, (
        "The number of parameter names must match the number of sample columns."
    )
    assert n_cols > 0, "n_cols must be positive."

    n_rows = int(np.ceil(n_params / n_cols))
    
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(
            figsize_per_col[0] * n_cols,
            figsize_per_col[1] * n_rows,
        ),
        squeeze=False,
    )

    axes = axes.flatten()

    for i in range(n_params):
        if method is None:
            axes[i].plot(post_unnormed[:, i], c="gray", alpha=0.8)
        else:
            axes[i].plot(post_unnormed[:, i], c=styles[method]["color"], alpha=0.8)
        axes[i].set_title(f"${labels_common[i]}$")
        axes[i].set_xlabel("Sample")
        axes[i].set_ylabel("Value")

    # Remove unused subplots
    for i in range(n_params, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()

    if (save_path is not None) and (file_name is not None):
        out_dir = Path(save_path) / "Images"
        os.makedirs(out_dir, exist_ok=True)
        fig.savefig(out_dir / f"{file_name}.pdf", bbox_inches="tight")

    if show:
        plt.show()

    return fig, axes[:n_params]

def fmt_sci(x, digits=1):
    """Format a number as a LaTeX string: 1.23\\times10^{-5}"""
    if x == 0 or not np.isfinite(x):
        return f"{x:.{digits}g}"      # was :f, now :g
    exp = int(np.floor(np.log10(abs(x))))
    if -2 <= exp <= 2:
        return f"{x:.{digits}g}"
    mant = x / 10**exp
    return rf"{mant:.{digits}f}\!\times\!10^{{{exp}}}"
    
def plot_bias_histograms(mu_list, mu_nn, names, param_labels=param_labels,
                         cov=None, bins=20, sim_path=None, file_name="histogram",
                         n_cols=3, subplot_size=(4, 4)):
    n_params = mu_list.shape[1]
    n_cols = min(n_cols, n_params)
    n_rows = int(np.ceil(n_params / n_cols))

    figs, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(subplot_size[0] * n_cols, subplot_size[1] * n_rows),
        squeeze=False,
    )
    axes_flat = axes.ravel()

    for idx in range(n_params):
        ax = axes_flat[idx]
        bias = mu_list[:, idx] - mu_nn[:, idx]

        if cov is not None:
            bias = bias / np.sqrt(cov[:, idx, idx])
            mean, std = 0, 1
            x_label = "Pull"
            hist_range = (-4, 4)
        else:
            mean, std = np.mean(bias), np.std(bias)
            if std == 0:
                raise ValueError(
                    f"All bias values for parameter '{names[idx]}' are identical "
                    f"({bias[0]}); refusing to plot a degenerate histogram."
                )
            x_label = "Bias"
            hist_range = None

        label = param_labels.get(names[idx], names[idx])
        ax.hist(bias, density=True, bins=bins, range=hist_range,
                color=BLUE, alpha=0.8, label=rf"${label}$")

        if cov is not None:
            ax.set_xlim(-4, 4)
            x = np.linspace(-4, 4, 200)
        else:
            x_min, x_max = bias.min(), bias.max()
            margin = x_max - x_min
            x = np.linspace(x_min - 0.2 * margin, x_max + 0.2 * margin, 100)

        ax.plot(x, stats.norm.pdf(x, loc=mean, scale=std),
                color=RED, lw=2,
                label = rf"$\mathcal{{N}}({fmt_sci(mean)},\,{fmt_sci(std)})$") #rf"$\mathcal{{N}}({mean:.1e},\ {std:.1e})$")
        ax.axvline(0, lw=2, c="k", ls="--", alpha=0.2)
        
        # Make room: raise the top of the y-axis so the legend sits above the data
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(ymin, ymax * 1.35)
        
        ax.legend(loc="best")

        ax.set_xlabel(x_label)
        ax.set_ylabel("Density")

    # Hide any unused axes in the last row
    for ax in axes_flat[n_params:]:
        ax.set_visible(False)

    plt.tight_layout()
    if sim_path is not None:
        _save_fig(figs, sim_path, file_name)
    plt.show()

def _per_param_summary(values, interval="perc"):
    """
    Per-parameter summary statistics of an ``(N, P)`` values array.

    Returns
    -------
    means : (P,) array of per-parameter means.
    err : (2, P) array of asymmetric [lo, hi] scatter around the mean.
    sem : (P,) standard error of each mean (0 when ``N == 1``).
    """
    values = np.asarray(values, dtype=float)
    N, P = values.shape
    means, lo, hi, sem = [], [], [], []
    for i in range(P):
        v = values[:, i]
        m = v.mean()
        means.append(m)
        sem.append(v.std(ddof=1) / np.sqrt(N) if N > 1 else 0.0)
        if interval == "perc":
            p16, p84 = np.percentile(v, [16, 84])
            lo.append(m - p16)
            hi.append(p84 - m)
        else:
            s = v.std(ddof=1) if N > 1 else 0.0
            lo.append(s)
            hi.append(s)
    return np.array(means), np.array([lo, hi]), np.array(sem)


def _plot_point_errorbars(values, names, xlabel, vlines, param_labels=param_labels,
                          interval="perc", show_sem=True,
                          sim_path=None, file_name="summary"):
    """
    One row per parameter: scatter bar plus mean +/- s.e.m. overlay.

    vlines : sequence of ``(x, lw, linestyle, alpha)`` reference vertical lines.
    """
    means, err, sem = _per_param_summary(values, interval)
    n_params = len(names)
    y = np.arange(n_params)[::-1]  # first parameter at the top

    fig, ax = plt.subplots(figsize=(6, 0.6 * n_params + 1.5))

    # Scatter (thin bar with caps)
    ax.errorbar(means, y, xerr=err, fmt="none", ecolor=BLUE,
                elinewidth=1.5, capsize=4, label="Scatter")
    # Mean and its standard error (thick bar)
    ax.errorbar(means, y, xerr=sem if show_sem else None, fmt="o", color=RED,
                ms=6, elinewidth=4, capsize=0,
                label=r"Mean $\pm$ s.e.m." if show_sem else "Mean")

    for x, lw, ls, alpha in vlines:
        ax.axvline(x, lw=lw, c="k", ls=ls, alpha=alpha)

    ax.set_yticks(y)
    ax.set_yticklabels([rf"${param_labels.get(n, n)}$" for n in names])
    ax.set_ylim(-0.7, n_params - 0.3)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="best")

    plt.tight_layout()
    if sim_path is not None:
        _save_fig(fig, sim_path, file_name)
    plt.show()
    return fig, ax


def plot_bias_summary(mu_list, mu_nn, cov_list, names, param_labels=param_labels,
                      interval="perc", show_sem=True,
                      sim_path=None, file_name="bias_summary"):
    """
    One row per parameter:
      point = mean of (mu_list - mu_nn) / sigma_ref
      bar   = scatter of that quantity (left/right)
      thick = standard error on the mean (optional)

    sigma_ref = sqrt(diag(cov_list)) of the reference method, per sample.
    cov_list : (N, P, P), or a single (P, P) matrix used for all samples.
    interval : "std"  -> symmetric +/- std
               "perc" -> 16th-84th percentiles (asymmetric left/right)
    """
    cov_list = np.asarray(cov_list)
    # sigma_ref: (N, P) for per-sample covariances, (P,) for a single matrix
    sigma_ref = np.sqrt(np.diagonal(cov_list, axis1=-2, axis2=-1))
    values = (np.asarray(mu_list) - np.asarray(mu_nn)) / sigma_ref
    _plot_point_errorbars(
        values, names, r"Bias / $\sigma_{\rm ref}$",
        vlines=[(0, 2, "--", 0.3), (-1, 1, ":", 0.2), (1, 1, ":", 0.2)],
        param_labels=param_labels, interval=interval, show_sem=show_sem,
        sim_path=sim_path, file_name=file_name,
    )


def plot_covariance_ratio(cov_list_1, cov_list_2, names,
                          param_labels=param_labels,
                          interval="perc", show_sem=True,
                          sim_path=None, file_name="covariance_ratio"):
    """
    One row per parameter:
      point = mean of the ratio of covariance diagonal elements
      bar   = scatter of that ratio (left/right)
      thick = standard error on the mean (optional)

    ratio = diag(cov_list_1) / diag(cov_list_2)

    cov_list_1, cov_list_2 : (N, P, P), or a single (P, P) matrix.
    interval : "std"  -> symmetric +/- std
               "perc" -> 16th-84th percentiles (asymmetric left/right)
    """
    cov_list_1 = np.asarray(cov_list_1)
    cov_list_2 = np.asarray(cov_list_2)

    # Broadcast a single covariance matrix across samples if necessary
    if cov_list_1.ndim == 2:
        cov_list_1 = cov_list_1[None, :, :]
    if cov_list_2.ndim == 2:
        cov_list_2 = cov_list_2[None, :, :]

    diag_1 = np.diagonal(cov_list_1, axis1=-2, axis2=-1)
    diag_2 = np.diagonal(cov_list_2, axis1=-2, axis2=-1)
    values = diag_1 / diag_2
    _plot_point_errorbars(
        values, names, r"$C_1/C_2$ (diagonal variances)",
        vlines=[(1, 2, "--", 0.3), (0, 1, ":", 0.2)],
        param_labels=param_labels, interval=interval, show_sem=show_sem,
        sim_path=sim_path, file_name=file_name,
    )
