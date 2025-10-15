import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap

"""
Enhanced visualization module for ARC Compressor with:
- Attention map visualization
- Pattern analysis visualization  
- Training progress analytics
- Solution confidence visualization
- Interpretability features
"""

np.random.seed(0)
torch.manual_seed(0)


# Enhanced color palette for better visualization
color_list = np.array([
    [0, 0, 0],        # black
    [30, 147, 255],   # blue
    [249, 60, 49],    # red
    [79, 204, 48],    # green
    [255, 220, 0],    # yellow
    [153, 153, 153],  # gray
    [229, 58, 163],   # magenta
    [255, 133, 27],   # orange
    [135, 216, 241],  # light blue
    [146, 18, 49],    # brown
])

# Additional colors for visualization
attention_colormap = plt.cm.plasma
confidence_colormap = plt.cm.viridis
uncertainty_colormap = plt.cm.Reds


def convert_color(grid):
    """Convert grid to RGB colors with enhanced palette."""
    return np.clip(np.matmul(grid, color_list), 0, 255).astype(np.uint8)


def plot_attention_maps(logger, attention_maps, save_path=None):
    """
    Visualize attention maps from the enhanced model.
    
    Args:
        logger: Logger object with task information
        attention_maps: List of attention tensors from model
        save_path: Optional path to save the plot
    """
    if not attention_maps:
        return
        
    n_maps = len(attention_maps)
    fig, axes = plt.subplots(2, max(2, n_maps), figsize=(4*n_maps, 8))
    if n_maps == 1:
        axes = axes.reshape(-1, 1)
    
    for i, attn_map in enumerate(attention_maps):
        if i >= axes.shape[1]:
            break
            
        # Convert attention to numpy and normalize
        if isinstance(attn_map, torch.Tensor):
            attn_map = attn_map.detach().cpu().numpy()
        
        # Handle different attention map shapes
        if len(attn_map.shape) > 2:
            # Average over extra dimensions
            while len(attn_map.shape) > 2:
                attn_map = attn_map.mean(axis=-1)
        
        # Normalize attention values
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
        
        # Plot raw attention
        im1 = axes[0, i].imshow(attn_map, cmap=attention_colormap, aspect='equal')
        axes[0, i].set_title(f'Attention Map {i+1}')
        axes[0, i].axis('off')
        plt.colorbar(im1, ax=axes[0, i], fraction=0.046, pad=0.04)
        
        # Plot attention overlay on original grid if possible
        if hasattr(logger, 'task') and hasattr(logger.task, 'unprocessed_problem'):
            if logger.task.n_test > 0:
                test_example = logger.task.unprocessed_problem['test'][0]
                input_grid = np.array(test_example['input'])
                
                # Resize attention to match input grid
                if attn_map.shape != input_grid.shape:
                    attn_resized = F.interpolate(
                        torch.tensor(attn_map).unsqueeze(0).unsqueeze(0).float(),
                        size=input_grid.shape, mode='bilinear', align_corners=False
                    ).squeeze().numpy()
                else:
                    attn_resized = attn_map
                
                # Create overlay
                input_rgb = convert_color((np.arange(10) == input_grid[:,:,None]).astype(np.float32))
                overlay = axes[1, i].imshow(input_rgb, alpha=0.7)
                attn_overlay = axes[1, i].imshow(attn_resized, cmap=attention_colormap, 
                                               alpha=0.5, aspect='equal')
                axes[1, i].set_title(f'Attention Overlay {i+1}')
                axes[1, i].axis('off')
    
    # Remove empty subplots
    for i in range(n_maps, axes.shape[1]):
        axes[0, i].remove()
        axes[1, i].remove()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    else:
        os.makedirs("plots/attention/", exist_ok=True)
        plt.savefig(f'plots/attention/{logger.task.task_name}_attention.png', 
                   bbox_inches='tight', dpi=150)
    
    plt.close()


def plot_solution_confidence(logger, solutions_with_confidence, save_path=None):
    """
    Visualize solution predictions with confidence scores.
    
    Args:
        logger: Logger object
        solutions_with_confidence: List of (solution, confidence) tuples
        save_path: Optional save path
    """
    n_solutions = len(solutions_with_confidence)
    if n_solutions == 0:
        return
        
    fig, axes = plt.subplots(1, n_solutions, figsize=(5*n_solutions, 5))
    if n_solutions == 1:
        axes = [axes]
    
    for i, (solution, confidence) in enumerate(solutions_with_confidence):
        if solution is None:
            continue
            
        # Handle different solution formats
        if isinstance(solution, (list, tuple)) and len(solution) > 0:
            grid = np.array(solution[0]) if len(solution) > 0 else np.array([[0]])
        else:
            grid = np.array(solution)
        
        # Convert to RGB
        if len(grid.shape) == 2:
            grid_rgb = convert_color((np.arange(10) == grid[:,:,None]).astype(np.float32))
        else:
            grid_rgb = grid
        
        # Plot solution
        axes[i].imshow(grid_rgb, aspect='equal')
        axes[i].set_title(f'Solution {i+1}\nConfidence: {confidence:.3f}')
        axes[i].axis('off')
        
        # Add confidence color border
        for spine in axes[i].spines.values():
            spine.set_linewidth(5)
            spine.set_color(confidence_colormap(confidence))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    else:
        os.makedirs("plots/confidence/", exist_ok=True)
        plt.savefig(f'plots/confidence/{logger.task.task_name}_confidence.png', 
                   bbox_inches='tight', dpi=150)
    
    plt.close()


def plot_training_analytics(logger, save_path=None):
    """
    Plot comprehensive training analytics.
    
    Args:
        logger: Enhanced logger with training metrics
        save_path: Optional save path
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Loss curves
    if hasattr(logger, 'loss_curve') and logger.loss_curve:
        axes[0, 0].plot(logger.loss_curve, label='Total Loss', color='red', linewidth=2)
        if hasattr(logger, 'total_KL_curve') and logger.total_KL_curve:
            axes[0, 0].plot(logger.total_KL_curve, label='KL Loss', color='blue', alpha=0.7)
        if hasattr(logger, 'reconstruction_error_curve') and logger.reconstruction_error_curve:
            axes[0, 0].plot(logger.reconstruction_error_curve, label='Reconstruction', color='green', alpha=0.7)
        axes[0, 0].set_title('Training Loss Curves')
        axes[0, 0].set_xlabel('Training Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].set_yscale('log')
    
    # Uncertainty and confidence
    if hasattr(logger, 'uncertainty_curve') and logger.uncertainty_curve:
        axes[0, 1].plot(logger.uncertainty_curve, label='Uncertainty', color='orange', linewidth=2)
        if hasattr(logger, 'confidence_curve') and logger.confidence_curve:
            axes[0, 1].plot(logger.confidence_curve, label='Confidence', color='purple', linewidth=2)
        axes[0, 1].set_title('Uncertainty & Confidence')
        axes[0, 1].set_xlabel('Training Step')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].legend()
    
    # Ensemble agreement
    if hasattr(logger, 'ensemble_agreement_curve') and logger.ensemble_agreement_curve:
        axes[0, 2].plot(logger.ensemble_agreement_curve, color='brown', linewidth=2)
        axes[0, 2].set_title('Ensemble Agreement')
        axes[0, 2].set_xlabel('Training Step')
        axes[0, 2].set_ylabel('Agreement Score')
    
    # KL component breakdown
    if hasattr(logger, 'KL_curves') and logger.KL_curves:
        for name, curve in logger.KL_curves.items():
            if curve:
                axes[1, 0].plot(curve, label=name, alpha=0.7)
        axes[1, 0].set_title('KL Components')
        axes[1, 0].set_xlabel('Training Step')
        axes[1, 0].set_ylabel('KL Divergence')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1, 0].set_yscale('log')
    
    # Solution frequency heatmap
    if hasattr(logger, 'solution_contributions_log') and logger.solution_contributions_log:
        contribution_matrix = []
        for contributions in logger.solution_contributions_log[-50:]:  # Last 50 steps
            step_contributions = [contrib[1] for contrib in contributions]
            contribution_matrix.append(step_contributions)
        
        if contribution_matrix:
            contribution_array = np.array(contribution_matrix)
            im = axes[1, 1].imshow(contribution_array.T, aspect='auto', cmap='viridis')
            axes[1, 1].set_title('Solution Contributions (Last 50 Steps)')
            axes[1, 1].set_xlabel('Training Step')
            axes[1, 1].set_ylabel('Solution Index')
            plt.colorbar(im, ax=axes[1, 1])
    
    # Beam search evolution
    if hasattr(logger, 'beam_solutions') and logger.beam_solutions:
        beam_scores = [score for score, _ in logger.beam_solutions]
        beam_strategies = [candidate['strategy'] for _, candidate in logger.beam_solutions]
        
        # Score distribution
        axes[1, 2].bar(range(len(beam_scores)), beam_scores, 
                      color=[plt.cm.Set3(i) for i in range(len(beam_scores))])
        axes[1, 2].set_title('Current Beam Search Scores')
        axes[1, 2].set_xlabel('Beam Position')
        axes[1, 2].set_ylabel('Score')
        
        # Add strategy labels
        for i, (score, strategy) in enumerate(zip(beam_scores, beam_strategies)):
            axes[1, 2].text(i, score + 0.01, strategy, rotation=45, ha='left', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    else:
        os.makedirs("plots/analytics/", exist_ok=True)
        plt.savefig(f'plots/analytics/{logger.task.task_name}_analytics.png', 
                   bbox_inches='tight', dpi=150)
    
    plt.close()


def plot_pattern_analysis(task, save_path=None):
    """
    Visualize pattern analysis for a task.
    
    Args:
        task: Task object with pattern analysis
        save_path: Optional save path
    """
    if not hasattr(task, 'task_patterns'):
        return
        
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Pattern presence radar chart
    patterns = task.task_patterns
    pattern_names = ['Rotation', 'Reflection', 'Scaling', 'Color Mapping', 'Size Changes']
    pattern_values = [
        patterns['has_rotation'],
        patterns['has_reflection'], 
        patterns['has_scaling'],
        patterns['has_color_mapping'],
        patterns['size_changes']
    ]
    
    # Convert boolean to numeric
    pattern_numeric = [float(val) for val in pattern_values]
    
    # Radar chart
    angles = np.linspace(0, 2*np.pi, len(pattern_names), endpoint=False)
    pattern_numeric += pattern_numeric[:1]  # Complete the circle
    angles = np.concatenate((angles, [angles[0]]))
    
    axes[0, 0].plot(angles, pattern_numeric, 'o-', linewidth=2, color='blue')
    axes[0, 0].fill(angles, pattern_numeric, alpha=0.25, color='blue')
    axes[0, 0].set_xticks(angles[:-1])
    axes[0, 0].set_xticklabels(pattern_names)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_title('Pattern Detection')
    axes[0, 0].grid(True)
    
    # Difficulty and complexity
    difficulty_data = {
        'Difficulty Score': task.difficulty_score,
        'Pattern Complexity': patterns['pattern_complexity'] / 3.0,  # Normalize
        'Task Completeness': 1.0  # Placeholder
    }
    
    bars = axes[0, 1].bar(difficulty_data.keys(), difficulty_data.values(), 
                         color=['red', 'orange', 'green'])
    axes[0, 1].set_title('Task Metrics')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_ylim(0, 1)
    
    # Add value labels on bars
    for bar, value in zip(bars, difficulty_data.values()):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                       f'{value:.3f}', ha='center', va='bottom')
    
    # Example transformations visualization
    if hasattr(task, 'unprocessed_problem') and task.unprocessed_problem['train']:
        example = task.unprocessed_problem['train'][0]
        input_grid = np.array(example['input'])
        output_grid = np.array(example['output'])
        
        # Input
        input_rgb = convert_color((np.arange(10) == input_grid[:,:,None]).astype(np.float32))
        axes[1, 0].imshow(input_rgb, aspect='equal')
        axes[1, 0].set_title('Example Input')
        axes[1, 0].axis('off')
        
        # Output
        output_rgb = convert_color((np.arange(10) == output_grid[:,:,None]).astype(np.float32))
        axes[1, 1].imshow(output_rgb, aspect='equal')
        axes[1, 1].set_title('Example Output')
        axes[1, 1].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    else:
        os.makedirs("plots/patterns/", exist_ok=True)
        plt.savefig(f'plots/patterns/{task.task_name}_patterns.png', 
                   bbox_inches='tight', dpi=150)
    
    plt.close()


def create_interpretability_report(logger, save_path=None):
    """
    Create a comprehensive interpretability report.
    
    Args:
        logger: Enhanced logger with all training information
        save_path: Optional save path for the report
    """
    # Create a multi-page report
    from matplotlib.backends.backend_pdf import PdfPages
    
    report_path = save_path or f'plots/reports/{logger.task.task_name}_report.pdf'
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    with PdfPages(report_path) as pdf:
        # Page 1: Training Analytics
        plot_training_analytics(logger)
        pdf.savefig(bbox_inches='tight')
        plt.close()
        
        # Page 2: Pattern Analysis
        if hasattr(logger, 'task'):
            plot_pattern_analysis(logger.task)
            pdf.savefig(bbox_inches='tight')
            plt.close()
        
        # Page 3: Solution Confidence
        if hasattr(logger, 'beam_solutions') and logger.beam_solutions:
            solutions_with_conf = [(candidate['solution'], candidate['confidence']) 
                                 for _, candidate in logger.beam_solutions[:3]]
            plot_solution_confidence(logger, solutions_with_conf)
            pdf.savefig(bbox_inches='tight')
            plt.close()
        
        # Page 4: Problem Visualization (original function)
        plot_problem(logger)
        pdf.savefig(bbox_inches='tight')
        plt.close()
    
    print(f"Interpretability report saved to: {report_path}")


def plot_problem(logger):
    """Enhanced problem plotting with additional annotations."""
    # Original implementation with enhancements
    n_train = logger.task.n_train
    n_test = logger.task.n_test
    n_examples = logger.task.n_examples
    n_x = logger.task.n_x
    n_y = logger.task.n_y
    pixels = 255+np.zeros([n_train+n_test, 2*n_x+2, 2, 2*n_y+8, 3], dtype=np.uint8)
    
    for example_num in range(n_examples):
        if example_num < n_train:
            subsplit = 'train'
            subsplit_example_num = example_num
        else:
            subsplit = 'test'
            subsplit_example_num = example_num - n_train
            
        for mode_num, mode in enumerate(('input', 'output')):
            if subsplit == 'test' and mode == 'output':
                continue
            grid = np.array(logger.task.unprocessed_problem[subsplit][subsplit_example_num][mode])
            grid = (np.arange(10)==grid[:,:,None]).astype(np.float32)
            grid = convert_color(grid)
            repeat_grid = np.repeat(grid, 2, axis=0)
            repeat_grid = np.repeat(repeat_grid, 2, axis=1)
            pixels[example_num,n_x+1-grid.shape[0]:n_x+1+grid.shape[0],mode_num,n_y+4-grid.shape[1]:n_y+4+grid.shape[1],:] = repeat_grid
    
    pixels = pixels.reshape([(n_train+n_test)*(2*n_x+2), 2*(2*n_y+8), 3])
    
    os.makedirs("plots/", exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(pixels, aspect='equal', interpolation='none')
    
    # Enhanced annotations
    for example_num in range(n_examples):
        # Add difficulty and pattern indicators
        if hasattr(logger.task, 'difficulty_score'):
            difficulty_color = plt.cm.Reds(logger.task.difficulty_score)
            rect = patches.Rectangle((0, (2*n_x+2)*example_num), 10, 2*n_x+2, 
                                   linewidth=3, edgecolor=difficulty_color, facecolor='none')
            ax.add_patch(rect)
        
        for mode_num, mode in enumerate(('input', 'output')):
            if example_num < n_train:
                subsplit = 'train'
                subsplit_example_num = example_num
            else:
                subsplit = 'test'
                subsplit_example_num = example_num - n_train
                
            ax.arrow((2*n_y+8)-3-0.5, (2*n_x+2)*example_num+1+n_x-0.5, 6, 0, 
                    width=0.5, fc='k', ec='k', length_includes_head=True)
            
            if subsplit == 'test' and mode == 'output':
                ax.text((2*n_y+8)+4+n_y-0.5, (2*n_x+2)*example_num+1+n_x-0.5, 
                       '?', size='xx-large', ha='center', va='center')
                continue
                
            grid = np.array(logger.task.unprocessed_problem[subsplit][subsplit_example_num][mode])
            for xline in range(grid.shape[0]+1):
                ax.plot(((2*n_y+8)*mode_num+4+n_y-grid.shape[1]-0.5, (2*n_y+8)*mode_num+4+n_y+grid.shape[1]-0.5),
                        ((2*n_x+2)*example_num+1+n_x-grid.shape[0]+2*xline-0.5,)*2,
                        color=(59/255, 59/255, 59/255), linewidth=0.3)
            for yline in range(grid.shape[1]+1):
                ax.plot(((2*n_y+8)*mode_num+4+n_y-grid.shape[1]+2*yline-0.5,)*2,
                        ((2*n_x+2)*example_num+1+n_x-grid.shape[0]-0.5, (2*n_x+2)*example_num+1+n_x+grid.shape[0]-0.5),
                        color=(59/255, 59/255, 59/255), linewidth=0.3)
    
    # Add title with task information
    title = f"Task: {logger.task.task_name}"
    if hasattr(logger.task, 'difficulty_score'):
        title += f" (Difficulty: {logger.task.difficulty_score:.3f})"
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.axis('off')
    plt.savefig(f'plots/{logger.task.task_name}_problem_enhanced.png', 
               bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close()


def plot_solution(logger, fname=None):
    """Enhanced solution plotting with confidence and uncertainty visualization."""
    # Implementation would include confidence overlays, uncertainty heatmaps,
    # and ensemble comparison visualizations
    pass  # Placeholder for enhanced solution plotting
