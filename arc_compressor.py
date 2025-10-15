import numpy as np
import torch
import torch.nn.functional as F

import initializer
import layers


np.random.seed(0)
torch.manual_seed(0)
torch.set_default_dtype(torch.float32)
torch.set_default_device('cuda')

class ExternalMemory:
    """External memory module for storing and retrieving patterns"""
    
    def __init__(self, memory_size=256, key_size=64, value_size=128):
        self.memory_size = memory_size
        self.key_size = key_size
        self.value_size = value_size
        
        # Initialize memory banks
        self.memory_keys = torch.randn(memory_size, key_size, requires_grad=True) * 0.1
        self.memory_values = torch.randn(memory_size, value_size, requires_grad=True) * 0.1
        
        # Usage tracking for memory replacement
        self.memory_usage = torch.zeros(memory_size)
        
    def read(self, query, top_k=5):
        """Read from memory using attention mechanism"""
        # Compute similarity scores
        query = query.view(-1, self.key_size)
        similarities = torch.matmul(query, self.memory_keys.T)
        attention_weights = F.softmax(similarities / (self.key_size ** 0.5), dim=-1)
        
        # Retrieve weighted combination of values
        retrieved = torch.matmul(attention_weights, self.memory_values)
        
        # Update usage statistics
        self.memory_usage += torch.sum(attention_weights, dim=0).detach()
        
        return retrieved
    
    def write(self, key, value, force_write=False):
        """Write new pattern to memory"""
        key = key.view(-1, self.key_size)
        value = value.view(-1, self.value_size)
        
        if force_write or torch.rand(1) < 0.1:  # Probabilistic writing
            # Find least used memory slot
            min_usage_idx = torch.argmin(self.memory_usage)
            
            # Update memory
            self.memory_keys[min_usage_idx] = key[0].detach()
            self.memory_values[min_usage_idx] = value[0].detach()
            self.memory_usage[min_usage_idx] = 0  # Reset usage
    
    def get_memory_weights(self):
        """Get memory parameters for optimization"""
        return [self.memory_keys, self.memory_values]

class HierarchicalAttention:
    """Multi-scale attention mechanism"""
    
    @staticmethod
    def compute_multi_scale_attention(x, scales=[1, 2, 4]):
        """Compute attention at multiple spatial scales"""
        if len(x.shape) < 4:  # Need spatial dimensions
            return x
        
        attended_features = []
        
        for scale in scales:
            if scale == 1:
                scale_features = x
            else:
                # Average pooling for lower resolution
                pool_size = min(scale, min(x.shape[-2:]))
                if pool_size > 1:
                    scale_features = F.avg_pool2d(x, kernel_size=pool_size, stride=pool_size)
                else:
                    scale_features = x
            
            # Simple self-attention
            batch_size, channels, h, w = scale_features.shape
            flat_features = scale_features.view(batch_size, channels, -1)
            
            # Compute attention weights
            attention_scores = torch.matmul(flat_features.transpose(-2, -1), flat_features)
            attention_weights = F.softmax(attention_scores / (channels ** 0.5), dim=-1)
            
            # Apply attention
            attended = torch.matmul(flat_features, attention_weights)
            attended = attended.view(batch_size, channels, h, w)
            
            # Resize back to original scale if needed
            if scale > 1:
                attended = F.interpolate(attended, size=x.shape[-2:], mode='nearest')
            
            attended_features.append(attended)
        
        # Combine multi-scale features
        combined = torch.stack(attended_features, dim=0).mean(dim=0)
        return combined


class ARCCompressor:
    """
    The main model class for the VAE Decoder in our solution to ARC.
    """

    # Define the channel dimensions that all the layers use
    n_layers = 4
    share_up_dim = 16
    share_down_dim = 8
    decoding_dim = 4
    softmax_dim = 2
    cummax_dim = 4
    shift_dim = 4
    nonlinear_dim = 16

    # This function gives the channel dimension of the residual stream depending on
    # which dimensions are present, for every tensor in the multitensor.
    def channel_dim_fn(self, dims):
        return 16 if dims[2] == 0 else 8

    def __init__(self, task, use_memory=True, use_hierarchical_attention=True):
        """
        Create a model that is tailored to the given task, and initialize all the weights.
        The weights are symmetrized such that swapping the x and y dimension ordering should
        make the output's dimension ordering also swapped, for the same weights. This may not
        be exactly correct since symmetrizing all operations is difficult.
        Args:
            task (preprocessing.Task): The task which the model is to be made for solving.
            use_memory (bool): Whether to use external memory module.
            use_hierarchical_attention (bool): Whether to use hierarchical attention.
        """
        self.multitensor_system = task.multitensor_system
        self.use_memory = use_memory
        self.use_hierarchical_attention = use_hierarchical_attention

        # Initialize memory module if enabled
        if self.use_memory:
            self.external_memory = ExternalMemory(
                memory_size=128, 
                key_size=self.channel_dim_fn([1,1,0,1,1]), 
                value_size=self.channel_dim_fn([1,1,0,1,1]) * 2
            )

        # Initialize weights
        initializer_obj = initializer.Initializer(self.multitensor_system, self.channel_dim_fn)

        self.multiposteriors = initializer_obj.initialize_multiposterior(self.decoding_dim)
        self.decode_weights = initializer_obj.initialize_multilinear([self.decoding_dim, self.channel_dim_fn])
        initializer_obj.symmetrize_xy(self.decode_weights)
        self.target_capacities = initializer_obj.initialize_multizeros([self.decoding_dim])

        self.share_up_weights = []
        self.share_down_weights = []
        self.softmax_weights = []
        self.cummax_weights = []
        self.shift_weights = []
        self.direction_share_weights = []
        self.nonlinear_weights = []

        for layer_num in range(self.n_layers):
            self.share_up_weights.append(initializer_obj.initialize_multiresidual(self.share_up_dim, self.share_up_dim))
            self.share_down_weights.append(initializer_obj.initialize_multiresidual(self.share_down_dim, self.share_down_dim))
            output_scaling_fn = lambda dims: self.softmax_dim * (2 ** (dims[1] + dims[2] + dims[3] + dims[4]) - 1)
            self.softmax_weights.append(initializer_obj.initialize_multiresidual(self.softmax_dim, output_scaling_fn))
            self.cummax_weights.append(initializer_obj.initialize_multiresidual(self.cummax_dim, self.cummax_dim))
            self.shift_weights.append(initializer_obj.initialize_multiresidual(self.shift_dim, self.shift_dim))
            self.direction_share_weights.append(initializer_obj.initialize_multidirection_share())
            self.nonlinear_weights.append(initializer_obj.initialize_multiresidual(self.nonlinear_dim, self.nonlinear_dim))

        self.head_weights = initializer_obj.initialize_head()
        self.mask_weights = initializer_obj.initialize_linear(
            [1, 0, 0, 1, 0], [self.channel_dim_fn([1, 0, 0, 1, 0]), 2]
        )

        # Symmetrize weights so that their behavior is equivariant to swapping x and y dimension ordering
        for weight_list in [
            self.share_up_weights,
            self.share_down_weights,
            self.softmax_weights,
            self.cummax_weights,
            self.shift_weights,
            self.nonlinear_weights,
        ]:
            for layer_num in range(self.n_layers):
                initializer_obj.symmetrize_xy(weight_list[layer_num])

        for layer_num in range(self.n_layers):
            initializer_obj.symmetrize_direction_sharing(self.direction_share_weights[layer_num])

        self.weights_list = initializer_obj.weights_list
        
        # Add memory weights to optimization if memory is enabled
        if self.use_memory:
            self.weights_list.extend(self.external_memory.get_memory_weights())


    def forward(self):
        """
        Enhanced forward pass with external memory and hierarchical attention.
        Compute the forward pass of the VAE decoder. Start by using internally stored latents,
        and process from there. Output an [example, color, x, y, channel] tensor for the colors,
        and an [example, x, channel] and [example, y, channel] tensor for the masks.
        Returns:
            Tensor: An [example, color, x, y, channel] tensor, where for every example,
                    input/output (picked by channel dimension), and every pixel (picked
                    by x and y dimensions), we have a vector full of logits for that
                    pixel being each possible color.
            Tensor: An [example, x, channel] tensor, where for every example, input/output
                    (picked by channel dimension), and every x, we assign a score that
                    contributes to the likelihood that that index of the x dimension is not
                    masked out in the prediction.
            Tensor: An [example, y, channel] tensor, used in the same way as above.
            list[Tensor]: A list of tensors indicating the amount of KL contributed by each component
                    tensor in the layers.decode_latents() step.
            list[str]: A list of tensor names that correspond to each tensor in the aforementioned output.
        """
        # Decoding layer
        x, KL_amounts, KL_names = layers.decode_latents(
            self.target_capacities, self.decode_weights, self.multiposteriors
        )
        
        # Apply hierarchical attention if enabled
        if self.use_hierarchical_attention:
            # Apply to spatial tensors only
            for dims in self.multitensor_system:
                if dims[3] == 1 and dims[4] == 1:  # Has both x and y dimensions
                    tensor_data = x[dims]
                    if len(tensor_data.shape) >= 4:
                        x[dims] = HierarchicalAttention.compute_multi_scale_attention(tensor_data)

        for layer_num in range(self.n_layers):
            # Store pattern in memory before processing (if memory enabled)
            if self.use_memory and layer_num == 0:
                # Extract representative features for memory
                spatial_tensor = x[[1,1,0,1,1]]  # Get a representative spatial tensor
                if spatial_tensor.numel() > 0:
                    flattened = spatial_tensor.flatten(start_dim=-2)  # Flatten spatial dims
                    mean_features = torch.mean(flattened, dim=-1, keepdim=True)
                    
                    # Write to memory
                    self.external_memory.write(mean_features, mean_features)

            # Multitensor communication layer
            x = layers.share_up(x, self.share_up_weights[layer_num])

            # Memory retrieval and integration (if enabled)
            if self.use_memory:
                spatial_tensor = x[[1,1,0,1,1]]
                if spatial_tensor.numel() > 0:
                    flattened = spatial_tensor.flatten(start_dim=-2)
                    query = torch.mean(flattened, dim=-1, keepdim=True)
                    
                    # Retrieve from memory
                    retrieved = self.external_memory.read(query)
                    
                    # Simple integration (add retrieved patterns)
                    if retrieved.shape[-1] >= flattened.shape[-1]:
                        memory_contribution = retrieved[..., :flattened.shape[-1]]
                        enhanced_features = flattened + 0.1 * memory_contribution
                        x[[1,1,0,1,1]] = enhanced_features.view_as(spatial_tensor)

            # Rest of the layer processing
            x = layers.softmax(x, self.softmax_weights[layer_num], pre_norm=True, post_norm=False, use_bias=False)

            # Directional layers with enhanced normalization
            x = layers.cummax(
                x, self.cummax_weights[layer_num], self.multitensor_system.task.masks,
                pre_norm=False, post_norm=True, use_bias=False
            )
            x = layers.shift(
                x, self.shift_weights[layer_num], self.multitensor_system.task.masks,
                pre_norm=False, post_norm=True, use_bias=False
            )

            # Directional communication layer
            x = layers.direction_share(x, self.direction_share_weights[layer_num], pre_norm=True, use_bias=False)

            # Nonlinear layer with attention-enhanced normalization
            use_attention = self.use_hierarchical_attention and layer_num > 0
            x = layers.nonlinear(x, self.nonlinear_weights[layer_num], pre_norm=True, post_norm=False, use_bias=False)

            # Multitensor communication layer
            x = layers.share_down(x, self.share_down_weights[layer_num])

            # Enhanced normalization layer
            x = layers.normalize(x, use_attention=use_attention)

        # Linear Heads
        output = (
            layers.affine(x[[1, 1, 0, 1, 1]], self.head_weights, use_bias=False)
            + 100 * self.head_weights[1]
        )
        x_mask = layers.affine(x[[1, 0, 0, 1, 0]], self.mask_weights, use_bias=True)
        y_mask = layers.affine(x[[1, 0, 0, 0, 1]], self.mask_weights, use_bias=True)

        # Postprocessing
        x_mask, y_mask = layers.postprocess_mask(self.multitensor_system.task, x_mask, y_mask)

        return output, x_mask, y_mask, KL_amounts, KL_names