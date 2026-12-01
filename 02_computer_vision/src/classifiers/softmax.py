from builtins import range
import numpy as np
# from random import shuffle
# from past.builtins import xrange


def softmax_loss_naive(W, X, y, reg, compute_grad=True, debug_mode=False):
    """
    Softmax loss function, naive implementation (with loops)

    Inputs have dimension D, there are C classes, and we operate on minibatches
    of N examples.

    Inputs:
    - W: A numpy array of shape (D, C) containing weights.
    - X: A numpy array of shape (N, D) containing a minibatch of data.
    - y: A numpy array of shape (N,) containing training labels; y[i] = c means
      that X[i] has label c, where 0 <= c < C.
    - reg: (float) regularization strength

    Returns a tuple of:
    - loss as single float
    - gradient with respect to weights W; an array of same shape as W
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)


    # compute the loss and the gradient
    num_classes = W.shape[1]
    num_train = X.shape[0]
    for i in range(num_train):

        # -------- XX --------
        # Forward Pass:
        # -------- XX --------
        scores1 = X[i].dot(W)

        # compute the probabilities in numerically stable way
        scores2 = np.max(scores1)

        scores = scores1 - scores2
        p1 = np.exp(scores)
        p2 = np.sum(p1)
        p3 = 1/p2
        p = p1 * p3  # normalize
        logp = np.log(p)
        loss -= logp[y[i]]  # negative log probability is the loss

        # -------- XX -------- || -------- XX --------
        # DEBUG: Forward Pass Shapes
        # -------- XX -------- || -------- XX -------- 
        if debug_mode:
            print("DEBUG: Forward Pass Shapes")
            print("X[i]:", X[i].shape)
            print("W:", W.shape)
            print("scores1:", scores1.shape)
            print("scores2:", scores2.shape)
            print("scores:", scores.shape)
            print("p:", p.shape)
            print("logp:", logp.shape)
            print('-'*100)


        # -------- XX --------
        # Backward Pass:
        # -------- XX --------
        if compute_grad:
            d_loss = -1
            d_logp = np.zeros_like(logp)  
            d_logp[y[i]] = d_loss * 1

            d_p = d_logp * (1/p)
            d_p1 = d_p * p3
            d_p3 = np.sum(d_p * p1)
            d_p2 = d_p3 * (-1/(p2**2))
            d_p1 += d_p2 * np.ones_like(p1)
            d_scores = d_p1 * p1
            # d_scores = d_p1 * np.exp(scores)
            d_scores1 = d_scores
            d_scores2 = np.sum(d_scores * (-1))
            temp = np.zeros_like(d_scores1)
            temp[np.argmax(scores1)] = 1 * d_scores2
            d_scores1 += temp

            dW_cce = (1/num_train) * X[i].reshape(-1, 1).dot(d_scores1.reshape(1, -1))
            dW_reg = reg * 2 * W
            dW += (dW_cce + dW_reg)

        # -------- XX -------- || -------- XX --------
        # DEBUG: Backward Pass Shapes
        # -------- XX -------- || -------- XX -------- 
        if compute_grad and debug_mode:
            print("DEBUG: Backward Pass Shapes")
            print("d_logp:", d_logp.shape)
            print("d_p:", d_p.shape)
            print("d_p3:", d_p3.shape)
            print("d_p2:", d_p2.shape)
            print("d_p1:", d_p1.shape)
            print("d_scores:", d_scores.shape)
            print("d_scores2:", d_scores2.shape)
            print("temp:", temp.shape)
            print("d_scores1:", d_scores1.shape)
            print("dW_cce:", dW_cce.shape)
            print("dW_reg:", dW_reg.shape)
            print("dW:", dW.shape)
            print('-'*100)


    # normalized loss plus regularization
    loss = loss / num_train + reg * np.sum(W * W)

    #############################################################################
    # TODO:                                                                     #
    # Compute the gradient of the loss function and store it dW.                #
    # Rather that first computing the loss and then computing the derivative,   #
    # it may be simpler to compute the derivative at the same time that the     #
    # loss is being computed. As a result you may need to modify some of the    #
    # code above to compute the gradient.                                       #
    #############################################################################


    return loss, dW


def softmax_loss_vectorized(W, X, y, reg, compute_grad=True, debug_mode=False):
    """
    Softmax loss function, vectorized version.

    Inputs and outputs are the same as softmax_loss_naive.
    """
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)


    #############################################################################
    # TODO:                                                                     #
    # Implement a vectorized version of the softmax loss, storing the           #
    # result in loss.                                                           #
    #############################################################################

    # -------- XX --------
    # Forward Pass:
    # -------- XX --------

    # Dot Product of X and W to get the scores for each class
    scores1 = X @ W  # shape (N, C)

    # Compute the probabilities in numerically stable way
    scores2 = np.max(scores1, axis=1, keepdims=True) # shape (N, 1)
    scores = scores1 - scores2

    # Softmax function on scores
    scores = np.exp(scores)  # shape (N, C)
    p = scores / np.sum(scores, axis=1, keepdims=True)  # shape (N, C)
    logp = np.log(p)  # shape (N, C)

    loss_cce = (-1/len(y)) * np.sum(logp[np.arange(len(y)), y])
    loss_reg = reg * np.sum(W * W)
    loss = loss_cce + loss_reg


    # -------- XX -------- || -------- XX --------
    # DEBUG: Forward Pass Shapes
    # -------- XX -------- || -------- XX -------- 
    if debug_mode:
        print("DEBUG: Forward Pass Shapes")
        print("X:", X.shape)
        print("W:", W.shape)
        print("scores1:", scores1.shape)
        print("scores:", scores.shape)
        print("p:", p.shape)
        print("logp:", logp.shape)
        print('-'*100)

    # -------- XX --------
    # Backward Pass:
    # -------- XX --------
    if compute_grad:

        # Compute grad_loss backwards past log node
        d_loss = -1/len(y) # shape ()
        d_logp = np.zeros_like(logp) # shape (N, C)
        d_logp[np.arange(len(y)), y] = d_loss * 1
        d_p = d_logp * (1/p) # shape (N, C)

        # Compute grad_loss backwards past softmax node
        # dp/dscores = diag(p) - np.dot(p.T, p) # shape (N, C, C)
        # d_scores = np.dot(dp/dx, dp) # shape (N, C)
        diag_p = np.expand_dims(np.eye(p.shape[-1]), axis=0) # shape (1, C, C)
        diag_p = diag_p * np.expand_dims(p, axis=-1) # shape (N, C, C)
        p_ed = np.expand_dims(p, axis=-1) # shape (N, C, 1)
        p_ed_T = np.transpose(p_ed, (0, 2, 1)) # shape (N, 1, C)
        p_sq = p_ed @ p_ed_T # shape (N, C, C)
        dp_dscores = diag_p - p_sq # shape (N, C, C)
        d_scores = dp_dscores @ np.expand_dims(d_p, axis=-1) # shape (N, C, 1)
        d_scores = np.squeeze(d_scores) # shape (N, C)

        # Compute grad_loss backwards past safety softmax node
        d_scores1 = d_scores
        d_scores2 = np.sum((-1*d_scores), axis=1, keepdims=True)
        mask = np.zeros_like(scores1) # shape (N, C)
        mask[np.arange(len(y)), np.argmax(scores1, axis=1)] = 1
        d_scores1 = d_scores1 + (mask*d_scores2) # shape (N, C)

        # Compute grad_loss backwards past W
        dW_cce = X.T @ d_scores1 # shape (D, C)
        dW_reg = reg * 2 * W # shape (D, C)
        dW = dW_cce + dW_reg


        # -------- XX -------- || -------- XX --------
        # DEBUG: Backward Pass Shapes
        # -------- XX -------- || -------- XX -------- 
        if compute_grad and debug_mode:
            print("DEBUG: Backward Pass Shapes")
            print("d_logp:", d_logp.shape)
            print("d_p:", d_p.shape)
            print("diag_p:", diag_p.shape)
            print("p_ed:", p_ed.shape)
            print("p_ed_T:", p_ed_T.shape)
            print("p_sq:", p_sq.shape)
            print("dp_dscores:", dp_dscores.shape)
            print("d_scores:", d_scores.shape)
            print("d_scores2:", d_scores2.shape)
            print("np.argmax(scores1):", np.argmax(scores1, axis=1).shape)
            print("mask:", mask.shape)
            print("d_scores1:", d_scores1.shape)
            print("dW_cce:", dW_cce.shape)
            print("dW_reg:", dW_reg.shape)
            print("dW:", dW.shape)
            print('-'*100)



    #############################################################################
    # TODO:                                                                     #
    # Implement a vectorized version of the gradient for the softmax            #
    # loss, storing the result in dW.                                           #
    #                                                                           #
    # Hint: Instead of computing the gradient from scratch, it may be easier    #
    # to reuse some of the intermediate values that you used to compute the     #
    # loss.                                                                     #
    #############################################################################


    return loss, dW
