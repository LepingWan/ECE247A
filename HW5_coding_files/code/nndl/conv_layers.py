import numpy as np
from nndl.layers import (
    affine_forward,
    affine_backward,
    relu_forward,
    relu_backward,
    softmax_loss,
    batchnorm_forward,
    batchnorm_backward,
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


def conv_forward_naive(x, w, b, conv_param):
    """
    A naive implementation of the forward pass for a convolutional layer.

    The input consists of N data points, each with C channels, height H and width
    W. We convolve each input with F different filters, where each filter spans
    all C channels and has height HH and width HH.

    Input:
    - x: Input data of shape (N, C, H, W)
    - w: Filter weights of shape (F, C, HH, WW)
    - b: Biases, of shape (F,)
    - conv_param: A dictionary with the following keys:
      - 'stride': The number of pixels between adjacent receptive fields in the
        horizontal and vertical directions.
      - 'pad': The number of pixels that will be used to zero-pad the input.

    Returns a tuple of:
    - out: Output data, of shape (N, F, H', W') where H' and W' are given by
      H' = 1 + (H + 2 * pad - HH) / stride
      W' = 1 + (W + 2 * pad - WW) / stride
    - cache: (x, w, b, conv_param)
    """
    pad = conv_param["pad"]
    stride = conv_param["stride"]

    # ================================================================ #
    # YOUR CODE HERE:
    #   Implement the forward pass of a convolutional neural network.
    #   Store the output as 'out'.
    #   Hint: to pad the array, you can use the function np.pad.
    # ================================================================ #

    num_inputs, _, height, width = x.shape
    num_filters, _, filter_height, filter_width = w.shape
    out_height = 1 + (height + 2 * pad - filter_height) // stride
    out_width = 1 + (width + 2 * pad - filter_width) // stride
    out = np.empty(
        (num_inputs, num_filters, out_height, out_width),
        dtype=np.result_type(x, w, b),
    )
    xpad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))

    for row in range(out_height):
        top = row * stride
        for col in range(out_width):
            left = col * stride
            window = xpad[:, :, top : top + filter_height, left : left + filter_width]
            for filt in range(num_filters):
                out[:, filt, row, col] = (
                    np.sum(window * w[filt], axis=(1, 2, 3)) + b[filt]
                )

    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    cache = (x, w, b, conv_param)
    return out, cache


def conv_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a convolutional layer.

    Inputs:
    - dout: Upstream derivatives.
    - cache: A tuple of (x, w, b, conv_param) as in conv_forward_naive

    Returns a tuple of:
    - dx: Gradient with respect to x
    - dw: Gradient with respect to w
    - db: Gradient with respect to b
    """
    num_inputs, num_filters, out_height, out_width = dout.shape
    x, w, b, conv_param = cache

    stride, pad = [conv_param["stride"], conv_param["pad"]]
    xpad = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)), mode="constant")
    _, _, filter_height, filter_width = w.shape

    # ================================================================ #
    # YOUR CODE HERE:
    #   Implement the backward pass of a convolutional neural network.
    #   Calculate the gradients: dx, dw, and db.
    # ================================================================ #

    dxpad = np.zeros_like(xpad, dtype=np.result_type(dout, w))
    dw = np.zeros_like(w, dtype=np.result_type(dout, x))
    db = dout.sum(axis=(0, 2, 3))

    for n in range(num_inputs):
        for filt in range(num_filters):
            for row in range(out_height):
                top = row * stride
                rows = slice(top, top + filter_height)
                for col in range(out_width):
                    left = col * stride
                    cols = slice(left, left + filter_width)
                    grad = dout[n, filt, row, col]
                    dw[filt] += xpad[n, :, rows, cols] * grad
                    dxpad[n, :, rows, cols] += w[filt] * grad

    height, width = x.shape[2:]
    dx = dxpad[:, :, pad : pad + height, pad : pad + width]

    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    return dx, dw, db


def max_pool_forward_naive(x, pool_param):
    """
    A naive implementation of the forward pass for a max pooling layer.

    Inputs:
    - x: Input data, of shape (N, C, H, W)
    - pool_param: dictionary with the following keys:
      - 'pool_height': The height of each pooling region
      - 'pool_width': The width of each pooling region
      - 'stride': The distance between adjacent pooling regions

    Returns a tuple of:
    - out: Output data
    - cache: (x, pool_param)
    """
    # ================================================================ #
    # YOUR CODE HERE:
    #   Implement the max pooling forward pass.
    # ================================================================ #

    num_inputs, channels, height, width = x.shape
    pool_height = pool_param["pool_height"]
    pool_width = pool_param["pool_width"]
    stride = pool_param["stride"]
    out_height = 1 + (height - pool_height) // stride
    out_width = 1 + (width - pool_width) // stride
    out = np.empty((num_inputs, channels, out_height, out_width), dtype=x.dtype)

    for row in range(out_height):
        top = row * stride
        for col in range(out_width):
            left = col * stride
            window = x[:, :, top : top + pool_height, left : left + pool_width]
            out[:, :, row, col] = np.max(window, axis=(2, 3))

    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #
    cache = (x, pool_param)
    return out, cache


def max_pool_backward_naive(dout, cache):
    """
    A naive implementation of the backward pass for a max pooling layer.

    Inputs:
    - dout: Upstream derivatives
    - cache: A tuple of (x, pool_param) as in the forward pass.

    Returns:
    - dx: Gradient with respect to x
    """
    x, pool_param = cache
    pool_height, pool_width, stride = (
        pool_param["pool_height"],
        pool_param["pool_width"],
        pool_param["stride"],
    )

    # ================================================================ #
    # YOUR CODE HERE:
    #   Implement the max pooling backward pass.
    # ================================================================ #

    num_inputs, channels, out_height, out_width = dout.shape
    dx = np.zeros_like(x, dtype=dout.dtype)
    inputs = np.arange(num_inputs)[:, None]
    channel_indices = np.arange(channels)[None, :]

    for row in range(out_height):
        top = row * stride
        for col in range(out_width):
            left = col * stride
            window = x[:, :, top : top + pool_height, left : left + pool_width]
            # Select the first maximum in row-major order if values tie.
            flat_window = window.reshape(num_inputs, channels, pool_height * pool_width)
            maxima = flat_window.argmax(axis=2)
            max_rows, max_cols = np.divmod(maxima, pool_width)
            # A pixel can receive gradients from several overlapping windows.
            dx[inputs, channel_indices, top + max_rows, left + max_cols] += (
                dout[:, :, row, col]
            )

    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    return dx


def spatial_batchnorm_forward(x, gamma, beta, bn_param):
    """
    Computes the forward pass for spatial batch normalization.

    Inputs:
    - x: Input data of shape (N, C, H, W)
    - gamma: Scale parameter, of shape (C,)
    - beta: Shift parameter, of shape (C,)
    - bn_param: Dictionary with the following keys:
      - mode: 'train' or 'test'; required
      - eps: Constant for numeric stability
      - momentum: Constant for running mean / variance. momentum=0 means that
        old information is discarded completely at every time step, while
        momentum=1 means that new information is never incorporated. The
        default of momentum=0.9 should work well in most situations.
      - running_mean: Array of shape (C,) giving running mean of features
      - running_var: Array of shape (C,) giving running variance of features

    Returns a tuple of:
    - out: Output data, of shape (N, C, H, W)
    - cache: Values needed for the backward pass
    """
    # ================================================================ #
    # YOUR CODE HERE:
    #   Implement the spatial batchnorm forward pass.
    #
    #   You may find it useful to use the batchnorm forward pass you
    #   implemented in HW #4.
    # ================================================================ #

    num_inputs, channels, height, width = x.shape
    flattened = x.transpose(0, 2, 3, 1).reshape(-1, channels)
    normalized, cache = batchnorm_forward(flattened, gamma, beta, bn_param)
    out = normalized.reshape(num_inputs, height, width, channels).transpose(0, 3, 1, 2)

    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    return out, cache


def spatial_batchnorm_backward(dout, cache):
    """
    Computes the backward pass for spatial batch normalization.

    Inputs:
    - dout: Upstream derivatives, of shape (N, C, H, W)
    - cache: Values from the forward pass

    Returns a tuple of:
    - dx: Gradient with respect to inputs, of shape (N, C, H, W)
    - dgamma: Gradient with respect to scale parameter, of shape (C,)
    - dbeta: Gradient with respect to shift parameter, of shape (C,)
    """

    # ================================================================ #
    # YOUR CODE HERE:
    #   Implement the spatial batchnorm backward pass.
    #
    #   You may find it useful to use the batchnorm forward pass you
    #   implemented in HW #4.
    # ================================================================ #

    num_inputs, channels, height, width = dout.shape
    flattened = dout.transpose(0, 2, 3, 1).reshape(-1, channels)
    dx_flat, dgamma, dbeta = batchnorm_backward(flattened, cache)
    dx = dx_flat.reshape(num_inputs, height, width, channels).transpose(0, 3, 1, 2)

    # ================================================================ #
    # END YOUR CODE HERE
    # ================================================================ #

    return dx, dgamma, dbeta
