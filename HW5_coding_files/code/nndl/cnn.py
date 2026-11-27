import numpy as np

from cs231n.fast_layers import (
    conv_forward_fast,
    conv_backward_fast,
    max_pool_forward_fast,
    max_pool_backward_fast,
)

from nndl.layers import (
    affine_forward,
    affine_backward,
    relu_forward,
    relu_backward,
    softmax_loss,
    batchnorm_forward,
    batchnorm_backward,
)
from nndl.conv_layers import (
    spatial_batchnorm_forward,
    spatial_batchnorm_backward,
)


""" 
This code was originally written for CS 231n at Stanford University
(cs231n.stanford.edu).  It has been modified in various areas for use in the
ECE 239AS class at UCLA.  This includes the descriptions of what code to
implement as well as some slight potential changes in variable names to be
consistent with class nomenclature.  We thank Justin Johnson & Serena Yeung for
permission to use this code.  To see the original version, please visit
cs231n.stanford.edu.  
"""


class ThreeLayerConvNet:
    """
    A three-layer convolutional network with the following architecture:

    conv - relu - 2x2 max pool - affine - relu - affine - softmax

    The network operates on minibatches of data that have shape (N, C, H, W)
    consisting of N images, each with height H and width W and with C input
    channels.
    """

    def __init__(
        self,
        input_dim: tuple[int, int, int] = (3, 32, 32),
        num_filters: int = 32,
        filter_size: int = 7,
        hidden_dim: int = 100,
        num_classes: int = 10,
        weight_scale: float = 1e-3,
        reg: float = 0.0,
        dtype: np.dtype = np.float32,
        use_batchnorm: bool = False,
    ):
        """
        Initialize a new network.

        Inputs:
        - input_dim: Tuple (C, H, W) giving size of input data
        - num_filters: Number of filters to use in the convolutional layer
        - filter_size: Size of filters to use in the convolutional layer
        - hidden_dim: Number of units to use in the fully-connected hidden layer
        - num_classes: Number of scores to produce from the final affine layer.
        - weight_scale: Scalar giving standard deviation for random initialization
          of weights.
        - reg: Scalar giving L2 regularization strength
        - dtype: numpy datatype to use for computation.
        - use_batchnorm: Normalize convolution and hidden affine activations
          before their ReLUs.
        """
        self.use_batchnorm = use_batchnorm
        self.reg = reg
        self.dtype = dtype

        channels, height, width = input_dim
        self.conv_param = {"stride": 1, "pad": (filter_size - 1) // 2}
        self.pool_param = {"pool_height": 2, "pool_width": 2, "stride": 2}
        conv_height = height + 2 * self.conv_param["pad"] - filter_size + 1
        conv_width = width + 2 * self.conv_param["pad"] - filter_size + 1
        pooled_size = num_filters * (conv_height // 2) * (conv_width // 2)

        filter_shape = (num_filters, channels, filter_size, filter_size)
        self.params = {
            "W1": (weight_scale * np.random.randn(*filter_shape)).astype(dtype),
            "b1": np.zeros(num_filters, dtype=dtype),
            "W2": (weight_scale * np.random.randn(pooled_size, hidden_dim)).astype(dtype),
            "b2": np.zeros(hidden_dim, dtype=dtype),
            "W3": (weight_scale * np.random.randn(hidden_dim, num_classes)).astype(dtype),
            "b3": np.zeros(num_classes, dtype=dtype),
        }
        if use_batchnorm:
            self.params.update(
                gamma1=np.ones(num_filters, dtype=dtype),
                beta1=np.zeros(num_filters, dtype=dtype),
                gamma2=np.ones(hidden_dim, dtype=dtype),
                beta2=np.zeros(hidden_dim, dtype=dtype),
            )
            self.bn_params = [{"mode": "train"}, {"mode": "train"}]

    def loss(self, X, y=None):
        """
        Evaluate loss and gradient for the three-layer convolutional network.

        Input / output: Same API as TwoLayerNet in fc_net.py.
        """
        params = self.params
        mode = "test" if y is None else "train"
        conv, conv_cache = conv_forward_fast(
            X.astype(self.dtype, copy=False), params["W1"], params["b1"], self.conv_param
        )
        if self.use_batchnorm:
            self.bn_params[0]["mode"] = mode
            conv, spatial_cache = spatial_batchnorm_forward(
                conv, params["gamma1"], params["beta1"], self.bn_params[0]
            )
        activated, conv_relu_cache = relu_forward(conv)
        height, width = activated.shape[2:]
        pool_height, pool_width = height - height % 2, width - width % 2
        pooled, pool_cache = max_pool_forward_fast(
            activated[:, :, :pool_height, :pool_width], self.pool_param
        )
        hidden, hidden_cache = affine_forward(pooled, params["W2"], params["b2"])
        if self.use_batchnorm:
            self.bn_params[1]["mode"] = mode
            hidden, batchnorm_cache = batchnorm_forward(
                hidden, params["gamma2"], params["beta2"], self.bn_params[1]
            )
        hidden, hidden_relu_cache = relu_forward(hidden)
        scores, score_cache = affine_forward(hidden, params["W3"], params["b3"])

        if y is None:
            return scores

        loss, dscores = softmax_loss(scores, y)
        grads = {}
        dhidden, grads["W3"], grads["b3"] = affine_backward(dscores, score_cache)
        dhidden = relu_backward(dhidden, hidden_relu_cache)
        if self.use_batchnorm:
            dhidden, grads["gamma2"], grads["beta2"] = batchnorm_backward(
                dhidden, batchnorm_cache
            )
        dpool, grads["W2"], grads["b2"] = affine_backward(dhidden, hidden_cache)
        dactivated = max_pool_backward_fast(dpool, pool_cache)
        if (pool_height, pool_width) != (height, width):
            dactivated = np.pad(
                dactivated, ((0, 0), (0, 0), (0, height - pool_height), (0, width - pool_width))
            )
        dconv = relu_backward(dactivated, conv_relu_cache)
        if self.use_batchnorm:
            dconv, grads["gamma1"], grads["beta1"] = spatial_batchnorm_backward(
                dconv, spatial_cache
            )
        _, grads["W1"], grads["b1"] = conv_backward_fast(dconv, conv_cache)

        for name in ("W1", "W2", "W3"):
            loss += 0.5 * self.reg * np.sum(params[name] ** 2)
            grads[name] += self.reg * params[name]
        return loss, grads
