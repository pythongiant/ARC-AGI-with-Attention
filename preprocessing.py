import json
import numpy as np
import torch
import torch.nn.functional as F
import multitensor_systems

np.random.seed(0)
torch.manual_seed(0)

class DataAugmentation:
    """Data augmentation methods for ARC tasks"""
    
    @staticmethod
    def geometric_augment(grid, mode='random'):
        """Apply geometric transformations to grid"""
        if mode == 'random':
            transforms = ['rotate_90', 'rotate_180', 'rotate_270', 'flip_h', 'flip_v', 'none']
            mode = np.random.choice(transforms)
        
        if mode == 'rotate_90':
            return np.rot90(grid, k=1)
        elif mode == 'rotate_180':
            return np.rot90(grid, k=2)
        elif mode == 'rotate_270':
            return np.rot90(grid, k=3)
        elif mode == 'flip_h':
            return np.flip(grid, axis=1)
        elif mode == 'flip_v':
            return np.flip(grid, axis=0)
        else:  # none
            return grid.copy()
    
    @staticmethod
    def color_augment(grid, max_colors=10):
        """Randomly permute colors while preserving structure"""
        unique_colors = np.unique(grid)
        if len(unique_colors) <= 1:
            return grid.copy()
        
        # Keep background (0) fixed, permute others
        non_zero_colors = unique_colors[unique_colors != 0]
        if len(non_zero_colors) > 1:
            permuted = np.random.permutation(non_zero_colors)
            color_map = {old: new for old, new in zip(non_zero_colors, permuted)}
            color_map[0] = 0  # Keep background
            
            new_grid = grid.copy()
            for old_color, new_color in color_map.items():
                new_grid[grid == old_color] = new_color
            return new_grid
        
        return grid.copy()
    
    @staticmethod
    def scale_augment(grid, scale_factor=None):
        """Scale grid up or down (simple nearest neighbor)"""
        if scale_factor is None:
            scale_factor = np.random.choice([0.5, 1.0, 2.0])
        
        if scale_factor == 1.0:
            return grid.copy()
        
        old_shape = grid.shape
        new_shape = (int(old_shape[0] * scale_factor), int(old_shape[1] * scale_factor))
        
        if new_shape[0] == 0 or new_shape[1] == 0:
            return grid.copy()
        
        # Simple nearest neighbor scaling
        x_indices = np.round(np.linspace(0, old_shape[0]-1, new_shape[0])).astype(int)
        y_indices = np.round(np.linspace(0, old_shape[1]-1, new_shape[1])).astype(int)
        
        return grid[np.ix_(x_indices, y_indices)]

class SyntheticTaskGenerator:
    """Generate synthetic ARC-like tasks for training"""
    
    @staticmethod
    def generate_pattern_completion_task(size=(8, 8), pattern_type='checkerboard'):
        """Generate a simple pattern completion task"""
        grid = np.zeros(size, dtype=int)
        
        if pattern_type == 'checkerboard':
            for i in range(size[0]):
                for j in range(size[1]):
                    grid[i, j] = (i + j) % 2 + 1
        elif pattern_type == 'stripes_h':
            for i in range(size[0]):
                grid[i, :] = (i % 2) + 1
        elif pattern_type == 'stripes_v':
            for j in range(size[1]):
                grid[:, j] = (j % 2) + 1
        elif pattern_type == 'diagonal':
            for i in range(size[0]):
                for j in range(size[1]):
                    if i == j:
                        grid[i, j] = 1
        
        # Create input by masking some parts
        input_grid = grid.copy()
        mask_ratio = 0.3
        mask = np.random.random(size) < mask_ratio
        input_grid[mask] = 0
        
        return {
            'input': input_grid.tolist(),
            'output': grid.tolist()
        }
    
    @staticmethod
    def generate_transformation_task(size=(6, 6), transform_type='rotate'):
        """Generate a transformation task"""
        # Create a simple shape
        base_grid = np.zeros(size, dtype=int)
        center = (size[0]//2, size[1]//2)
        
        # Create L-shape
        base_grid[center[0]-1:center[0]+2, center[1]] = 1
        base_grid[center[0]+1, center[1]:center[1]+2] = 1
        
        if transform_type == 'rotate':
            output_grid = np.rot90(base_grid, k=1)
        elif transform_type == 'mirror_h':
            output_grid = np.flip(base_grid, axis=1)
        elif transform_type == 'mirror_v':
            output_grid = np.flip(base_grid, axis=0)
        else:
            output_grid = base_grid.copy()
        
        return {
            'input': base_grid.tolist(),
            'output': output_grid.tolist()
        }

class Task:
    """
    A class that helps deal with task-specific operations such as preprocessing,
    grid shape handling, solution processing, etc. Sets up the task-specific
    multitensor system to be used to construct the network.
    """
    def __init__(self, task_name, problem, solution, enable_augmentation=False):
        self.task_name = task_name
        self.n_train = len(problem['train'])
        self.n_test = len(problem['test'])
        self.n_examples = self.n_train + self.n_test
        self.unprocessed_problem = problem
        self.enable_augmentation = enable_augmentation

        # Apply data augmentation if enabled
        if enable_augmentation:
            problem = self._augment_training_data(problem)
            self.n_train = len(problem['train'])
            self.n_examples = self.n_train + self.n_test

        self.shapes = self._collect_problem_shapes(problem)
        self._predict_solution_shapes()
        self._construct_multitensor_system(problem)
        self._compute_mask()
        self._create_problem_tensor(problem)

        self.solution = self._create_solution_tensor(solution) if solution else None
    
    def _augment_training_data(self, problem):
        """Augment training examples with geometric and color transformations"""
        augmented_problem = {
            'train': problem['train'].copy(),
            'test': problem['test'].copy()
        }
        
        original_train = problem['train'].copy()
        
        # Add augmented examples for each training example
        for example in original_train:
            input_grid = np.array(example['input'])
            output_grid = np.array(example['output'])
            
            # Apply same transformation to both input and output
            for aug_type in ['rotate_90', 'flip_h', 'color_permute']:
                if aug_type == 'color_permute':
                    aug_input = DataAugmentation.color_augment(input_grid)
                    aug_output = DataAugmentation.color_augment(output_grid)
                else:
                    aug_input = DataAugmentation.geometric_augment(input_grid, aug_type)
                    aug_output = DataAugmentation.geometric_augment(output_grid, aug_type)
                
                # Only add if augmentation actually changed something
                if not (np.array_equal(aug_input, input_grid) and np.array_equal(aug_output, output_grid)):
                    augmented_problem['train'].append({
                        'input': aug_input.tolist(),
                        'output': aug_output.tolist()
                    })
        
        return augmented_problem

    def _collect_problem_shapes(self, problem):
        """
        Extract input/output shapes for each example.
        """
        shapes = []
        for split_name in ['train', 'test']:
            for example in problem[split_name]:
                in_shape = list(np.array(example['input']).shape)
                out_shape = list(np.array(example['output']).shape) if 'output' in example else None
                shapes.append([in_shape, out_shape])
        return shapes

    def _predict_solution_shapes(self):
        """
        Predict output shapes when not explicitly provided.
        """
        self.in_out_same_size = all(tuple(inp) == tuple(out) for inp, out in self.shapes[:self.n_train])
        self.all_in_same_size = len({tuple(shape[0]) for shape in self.shapes}) == 1
        self.all_out_same_size = len({tuple(shape[1]) for shape in self.shapes if shape[1]}) == 1

        if self.in_out_same_size:
            for shape in self.shapes[self.n_train:]:
                shape[1] = shape[0]
        elif self.all_out_same_size:
            default_shape = self.shapes[0][1]
            for shape in self.shapes[self.n_train:]:
                shape[1] = default_shape
        else:
            max_x, max_y = self._get_max_dimensions()
            for shape in self.shapes[self.n_train:]:
                shape[1] = [max_x, max_y]

    def _get_max_dimensions(self):
        max_x, max_y = 0, 0
        for in_out_pair in self.shapes:
            for shape in in_out_pair:
                if shape:
                    max_x = max(max_x, shape[0])
                    max_y = max(max_y, shape[1])
        return max_x, max_y

    def _construct_multitensor_system(self, problem):
        """
        Build tensor system with appropriate sizes.
        """
        self.n_x = max(shape[i][0] for shape in self.shapes for i in range(2))
        self.n_y = max(shape[i][1] for shape in self.shapes for i in range(2))

        colors = {color 
                  for split in ['train', 'test']
                  for example in problem[split] 
                  for grid in [example['input'], example.get('output', [])]
                  for row in grid
                  for color in row}
        colors.add(0)  # Always include black as background

        self.colors = list(sorted(colors))
        self.n_colors = len(self.colors) - 1

        self.multitensor_system = multitensor_systems.MultiTensorSystem(
            self.n_examples, self.n_colors, self.n_x, self.n_y, self
        )

    def _create_problem_tensor(self, problem):
        """
        Convert input/output grids to tensors.
        """
        self.problem = np.zeros((self.n_examples, self.n_colors + 1, self.n_x, self.n_y, 2))
        
        for subsplit, n_examples in [('train', self.n_train), ('test', self.n_test)]:
            for example_num, example in enumerate(problem[subsplit]):
                new_example_num = example_num if subsplit == 'train' else self.n_train + example_num

                for mode in ('input', 'output'):
                    if subsplit == 'test' and mode == 'output':
                        continue

                    grid = self._create_grid_tensor(
                        example.get(mode, np.zeros(self.shapes[new_example_num][1]))
                    )
                    mode_num = 0 if mode == 'input' else 1
                    self.problem[new_example_num, :, :grid.shape[1], :grid.shape[2], mode_num] = grid

        self.problem = torch.from_numpy(np.argmax(self.problem, axis=1)).to(torch.get_default_device())

    def _create_grid_tensor(self, grid):
        return np.array([
            [[1 if self.colors.index(color) == ref_color else 0
              for color in row]
             for row in grid]
            for ref_color in range(self.n_colors + 1)
        ])

    def _create_solution_tensor(self, solution):
        """
        Convert solution grids to tensors for crossentropy evaluation.
        """
        solution_tensor = np.zeros((self.n_test, self.n_colors + 1, self.n_x, self.n_y))
        solution_tuple = ()

        for example_num, grid in enumerate(solution):
            solution_tuple += (tuple(map(tuple, grid)),)
            grid_tensor = self._create_grid_tensor(grid)
            # unfortunately sometimes the solution tensor will be bigger than (n_x, n_y), and in these cases
            # we'll never get the solution.
            min_x, min_y = min(grid_tensor.shape[1], self.n_x), min(grid_tensor.shape[2], self.n_y)
            solution_tensor[example_num, :, :min_x, :min_y] = grid_tensor[:, :min_x, :min_y]

        self.solution_hash = hash(solution_tuple)
        return torch.from_numpy(np.argmax(solution_tensor, axis=1)).to(torch.get_default_device())

    def _compute_mask(self):
        """
        Compute masks for activations and cross-entropies.
        """
        self.masks = np.zeros((self.n_examples, self.n_x, self.n_y, 2))

        for example_num, (in_shape, out_shape) in enumerate(self.shapes):
            for mode_num, shape in enumerate([in_shape, out_shape]):
                if shape:
                    x_mask = np.arange(self.n_x) < shape[0]
                    y_mask = np.arange(self.n_y) < shape[1]
                    self.masks[example_num, :, :, mode_num] = np.outer(x_mask, y_mask)

        self.masks = torch.from_numpy(self.masks).to(torch.get_default_dtype()).to(torch.get_default_device())


def preprocess_tasks(split, task_nums_or_task_names):
    """
    Preprocess tasks by loading problems and solutions.
    """
    with open(f'dataset/arc-agi_{split}_challenges.json', 'r') as f:
        problems = json.load(f)

    solutions = None if split == "test" else json.load(open(f'dataset/arc-agi_{split}_solutions.json'))
    
    task_names = list(problems.keys())
    
    return [Task(task_name,
                 problems[task_name],
                 solutions.get(task_name) if solutions else None)
            for task_name in task_names
            if task_name in task_nums_or_task_names or task_names.index(task_name) in task_nums_or_task_names]