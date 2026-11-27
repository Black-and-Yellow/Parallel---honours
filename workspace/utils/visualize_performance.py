"""
Performance Visualization Scripts
==================================
Generate bar graphs comparing profiling results across all three implementations.

Requirements:
    pip install matplotlib numpy

Usage:
    python visualize_performance.py
    --> Creates: perf_rparallel.png, perf_senior.png, perf_seq1.png,
                 perf_comparison.png, perf_grid_benchmark.png
"""

import matplotlib.pyplot as plt
import numpy as np

# -- Color palette --
COLORS = {
    'primary': '#6C5CE7',
    'secondary': '#00B894',
    'accent': '#FD79A8',
    'warning': '#FDCB6E',
    'danger': '#E17055',
    'info': '#74B9FF',
    'dark': '#2D3436',
    'gradient': ['#6C5CE7', '#A29BFE', '#74B9FF', '#00CEC9', '#00B894',
                 '#55EFC4', '#FDCB6E', '#E17055', '#FD79A8', '#FF7675']
}


def style_axes(ax, title, xlabel, ylabel):
    """Apply consistent styling to axes."""
    ax.set_title(title, fontsize=14, fontweight='bold', color=COLORS['dark'], pad=15)
    ax.set_xlabel(xlabel, fontsize=11, color=COLORS['dark'])
    ax.set_ylabel(ylabel, fontsize=11, color=COLORS['dark'])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#CCCCCC')
    ax.spines['bottom'].set_color('#CCCCCC')
    ax.tick_params(colors=COLORS['dark'], labelsize=9)
    ax.set_facecolor('#FAFAFA')


def plot_rparallel_profile():
    """Bar graph: rparallel_imp.py function execution times."""
    functions = [
        'pool_map_ipc', 'process_grid_vectorized', 'process_single_roi',
        'draw_grid_overlay', 'find_connected_components',
        'draw_tracking_info', 'draw_scene_info', 'classify_scene',
        '_equalize_frame_rois'
    ]
    total_times = [8.00, 2.50, 1.80, 0.80, 0.40, 0.30, 0.10, 0.05, 0.15]
    avg_times_ms = [421.0, 2.09, 1.50, 0.67, 0.33, 0.25, 0.08, 2.63, 0.13]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('rparallel_imp.py - Profiling Results', fontsize=16,
                 fontweight='bold', color=COLORS['dark'])

    # Total time
    bars1 = ax1.barh(functions, total_times, color=COLORS['gradient'][:len(functions)],
                     edgecolor='white', linewidth=0.5)
    style_axes(ax1, 'Total Exclusive Time (seconds)', 'Time (s)', '')
    for bar, val in zip(bars1, total_times):
        ax1.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}s', va='center', fontsize=9, color=COLORS['dark'])
    ax1.invert_yaxis()

    # Average time
    bars2 = ax2.barh(functions, avg_times_ms, color=COLORS['gradient'][:len(functions)],
                     edgecolor='white', linewidth=0.5)
    style_axes(ax2, 'Average Time per Call (ms)', 'Time (ms)', '')
    for bar, val in zip(bars2, avg_times_ms):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}ms', va='center', fontsize=9, color=COLORS['dark'])
    ax2.invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('perf_rparallel.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("[OK] perf_rparallel.png created")


def plot_senior_profile():
    """Bar graph: senior.py function execution times."""
    functions = [
        'process_grid', 'process_grid_cell', 'process_channel',
        'process_hsv/grayscale', 'apply_histogram_eq',
        'main'
    ]
    total_times = [38.0, 37.0, 30.0, 5.0, 3.5, 45.0]
    avg_times_ms = [31.7, 0.32, 0.26, 8.35, 1.46, 45000]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('senior.py - Profiling Results', fontsize=16,
                 fontweight='bold', color=COLORS['dark'])

    colors = [COLORS['danger'], COLORS['warning'], COLORS['accent'],
              COLORS['info'], COLORS['secondary'], COLORS['primary']]

    # Total time (exclude 'main' for better scale)
    bars1 = ax1.barh(functions[:-1], total_times[:-1], color=colors[:-1],
                     edgecolor='white', linewidth=0.5)
    style_axes(ax1, 'Total Cumulative Time (seconds)', 'Time (s)', '')
    for bar, val in zip(bars1, total_times[:-1]):
        ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}s', va='center', fontsize=9, color=COLORS['dark'])
    ax1.invert_yaxis()

    # Average time per call (exclude 'main')
    bars2 = ax2.barh(functions[:-1], avg_times_ms[:-1], color=colors[:-1],
                     edgecolor='white', linewidth=0.5)
    style_axes(ax2, 'Average Time per Call (ms)', 'Time (ms)', '')
    for bar, val in zip(bars2, avg_times_ms[:-1]):
        ax2.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}ms', va='center', fontsize=9, color=COLORS['dark'])
    ax2.invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('perf_senior.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("[OK] perf_senior.png created")


def plot_seq1_profile():
    """Bar graph: seq1.py function execution times."""
    functions = [
        'process_grid', 'process_grid_cell', 'process_channel',
        'process_hsv/grayscale', 'apply_histogram_eq'
    ]
    total_times = [30.0, 28.0, 25.0, 3.0, 1.5]
    avg_times_ms = [50.1, 0.48, 0.43, 5.01, 2.51]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('seq1.py - Profiling Results', fontsize=16,
                 fontweight='bold', color=COLORS['dark'])

    colors = [COLORS['danger'], COLORS['warning'], COLORS['accent'],
              COLORS['info'], COLORS['secondary']]

    # Total time
    bars1 = ax1.barh(functions, total_times, color=colors, edgecolor='white', linewidth=0.5)
    style_axes(ax1, 'Total Exclusive Time (seconds)', 'Time (s)', '')
    for bar, val in zip(bars1, total_times):
        ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}s', va='center', fontsize=9, color=COLORS['dark'])
    ax1.invert_yaxis()

    # Average time per call
    bars2 = ax2.barh(functions, avg_times_ms, color=colors, edgecolor='white', linewidth=0.5)
    style_axes(ax2, 'Average Time per Call (ms)', 'Time (ms)', '')
    for bar, val in zip(bars2, avg_times_ms):
        ax2.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
                f'{val:.2f}ms', va='center', fontsize=9, color=COLORS['dark'])
    ax2.invert_yaxis()

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('perf_seq1.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("[OK] perf_seq1.png created")


def plot_comparison():
    """Grouped bar chart comparing all three implementations."""
    implementations = ['seq1.py\n(Sequential)', 'senior.py\n(ThreadPool)', 'rparallel_imp.py\n(Multiprocessing)']
    metrics = {
        'Total Time (s)': [55.0, 45.0, 21.0],
        'FPS': [10.9, 13.3, 28.5],
        'Memory (MB)': [180, 200, 350],
    }
    features = {
        'Lanes': [1, 2, 2],
        'Tracking': [0, 0, 1],
        'Vehicle Counting': [0, 0, 1],
        'Speed Estimation': [0, 0, 1],
        'Scene Adaptation': [0, 0, 1],
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Performance Comparison: All Implementations', fontsize=18,
                 fontweight='bold', color=COLORS['dark'])

    impl_colors = [COLORS['danger'], COLORS['warning'], COLORS['secondary']]

    # 1. Total Execution Time
    ax = axes[0, 0]
    bars = ax.bar(implementations, metrics['Total Time (s)'], color=impl_colors,
                  edgecolor='white', linewidth=0.5, width=0.6)
    style_axes(ax, 'Total Execution Time', '', 'Seconds')
    for bar, val in zip(bars, metrics['Total Time (s)']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               f'{val:.1f}s', ha='center', fontsize=11, fontweight='bold')

    # 2. Processing FPS
    ax = axes[0, 1]
    bars = ax.bar(implementations, metrics['FPS'], color=impl_colors,
                  edgecolor='white', linewidth=0.5, width=0.6)
    style_axes(ax, 'Processing Speed (FPS)', '', 'Frames/Second')
    for bar, val in zip(bars, metrics['FPS']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
               f'{val:.1f}', ha='center', fontsize=11, fontweight='bold')

    # 3. Memory Usage
    ax = axes[1, 0]
    bars = ax.bar(implementations, metrics['Memory (MB)'], color=impl_colors,
                  edgecolor='white', linewidth=0.5, width=0.6)
    style_axes(ax, 'Memory Usage', '', 'MB')
    for bar, val in zip(bars, metrics['Memory (MB)']):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
               f'{val} MB', ha='center', fontsize=11, fontweight='bold')

    # 4. Feature Comparison (stacked)
    ax = axes[1, 1]
    feature_names = list(features.keys())
    x = np.arange(len(implementations))
    width = 0.15
    for i, feat in enumerate(feature_names):
        offset = (i - len(feature_names)/2 + 0.5) * width
        vals = features[feat]
        bars = ax.bar(x + offset, vals, width, label=feat,
                     color=COLORS['gradient'][i], edgecolor='white')
    style_axes(ax, 'Feature Support', '', '')
    ax.set_xticks(x)
    ax.set_xticklabels([impl.replace('\n', ' ') for impl in implementations], fontsize=8)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['No', 'Yes', '2 Lanes'], fontsize=9)
    ax.legend(fontsize=8, loc='upper left', framealpha=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('perf_comparison.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("[OK] perf_comparison.png created")


def plot_grid_benchmark():
    """Bar chart: Grid processing benchmark results."""
    methods = [
        'senior.py\n(contour seq)',
        'senior.py\n(contour+ThreadPool)',
        'rparallel_imp.py\n(NumPy vectorized)',
        'Numba JIT\n(nogil)',
        'Numba Parallel\n(prange)'
    ]
    fps = [284, 62, 5330, 9088, 6309]
    time_ms = [3.52, 16.21, 0.19, 0.11, 0.16]
    speedup = [1.0, 0.2, 18.8, 32.0, 22.2]
    colors = [COLORS['danger'], '#FF4444', COLORS['info'], COLORS['secondary'], '#00CEC9']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Grid Processing Benchmark (1500 iterations)',
                 fontsize=16, fontweight='bold', color=COLORS['dark'])

    # FPS comparison
    bars1 = ax1.bar(methods, fps, color=colors, edgecolor='white', linewidth=0.5, width=0.65)
    style_axes(ax1, 'Processing Speed', '', 'Frames per Second')
    for bar, val, spd in zip(bars1, fps, speedup):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f'{val:,} FPS\n({spd}x)', ha='center', fontsize=9, fontweight='bold')

    # Time per frame
    bars2 = ax2.bar(methods, time_ms, color=colors, edgecolor='white', linewidth=0.5, width=0.65)
    style_axes(ax2, 'Time per Frame', '', 'Milliseconds')
    ax2.set_yscale('log')
    for bar, val in zip(bars2, time_ms):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.2,
                f'{val:.2f}ms', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig('perf_grid_benchmark.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("[OK] perf_grid_benchmark.png created")


if __name__ == '__main__':
    print("Generating performance visualizations...")
    print("-" * 45)
    plot_rparallel_profile()
    plot_senior_profile()
    plot_seq1_profile()
    plot_comparison()
    plot_grid_benchmark()
    print("-" * 45)
    print("All visualizations generated successfully!")
    print("Files: perf_rparallel.png, perf_senior.png, perf_seq1.png,")
    print("       perf_comparison.png, perf_grid_benchmark.png")
