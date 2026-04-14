function [lambda, V, it, reshist] = lobpcg_corrected(A, Tfun, V0, tol, maxit)
% LOBPCG_CORRECTED Block Locally Optimal Preconditioned Conjugate Gradient
%   [lambda, V, it, reshist] = lobpcg_corrected(A, Tfun, V0, tol, maxit)
%   
%   Inputs:
%     A      - symmetric matrix (N x N) or function handle for A*x
%     Tfun   - preconditioner function handle (Tfun(x) applies T to x)
%     V0     - initial guess (N x k), columns should be orthonormal
%     tol    - convergence tolerance
%     maxit  - maximum number of iterations
%
%   Outputs:
%     lambda - computed eigenvalues (k x 1)
%     V      - computed eigenvectors (N x k)
%     it     - number of iterations performed
%     reshist- residual history

    % Input validation
    if nargin < 5
        error('Not enough input arguments');
    end
    
    [n, k] = size(V0);
    
    % Ensure initial vectors are orthonormal
    [V, ~] = qr(V0, 0);
    
    % Initialize conjugate directions as empty
    P = [];
    
    % Compute initial residuals
    if isa(A, 'function_handle')
        AV = A(V);
    else
        AV = A * V;
    end
    
    lambda = sum(V .* AV, 1).';
    R = AV - V .* lambda.';
    
    res = max(vecnorm(R, 2, 1));
    reshist = res;
    
    it = 0;
    delta = 1e-12; % threshold for discarding linearly dependent directions
    
    while res > tol && it < maxit
        % Apply preconditioner to residuals
        W = apply_T(Tfun, R);
        
        % Orthogonalize W against current V
        W = W - V * (V' * W);
        
        % QR factorization with column pivoting to handle rank deficiency
        if size(W, 2) > 0
            [Q, R_w, P_w] = qr(W, 0);
            % Check for small diagonal elements in R_w
            diag_R = abs(diag(R_w));
            valid_cols = diag_R > delta * max(diag_R);
            if any(valid_cols)
                W = Q(:, valid_cols);
            else
                W = [];
            end
        else
            W = [];
        end
        
        % Orthogonalize P against [V, W] if P exists
        if ~isempty(P)
            P = P - V * (V' * P);
            if ~isempty(W)
                P = P - W * (W' * P);
            end
            [Q, R_p, P_p] = qr(P, 0);
            diag_R = abs(diag(R_p));
            valid_cols = diag_R > delta * max(diag_R);
            if any(valid_cols)
                P = Q(:, valid_cols);
            else
                P = [];
            end
        end
        
        % Assemble search subspace
        U_blocks = {V};
        if ~isempty(W)
            U_blocks{end+1} = W;
        end
        if ~isempty(P)
            U_blocks{end+1} = P;
        end
        U = [U_blocks{:}];
        
        % Compute A*U
        if isa(A, 'function_handle')
            AU = A(U);
        else
            AU = A * U;
        end
        
        % Project onto subspace
        G = U' * AU;
        H = U' * U;
        
        % Symmetrize to handle numerical errors
        G = (G + G') / 2;
        H = (H + H') / 2;
        
        % Solve generalized eigenvalue problem
        try
            [C, D] = eig(full(G), full(H), 'vector');
            [dvals, idx] = sort(D, 'ascend');
            C = C(:, idx);
            dvals = dvals(idx);
        catch ME
            warning('Generalized eigenvalue problem failed, using standard eigenvalue problem');
            [C, D] = eig(full(G), 'vector');
            [dvals, idx] = sort(D, 'ascend');
            C = C(:, idx);
            dvals = dvals(idx);
        end
        
        % Take the k smallest eigenpairs
        if length(dvals) >= k
            C = C(:, 1:k);
            lambda = dvals(1:k);
        else
            % Not enough eigenvectors, pad with zeros (should not happen normally)
            warning('Not enough eigenvectors in subspace');
            C = [C, zeros(size(C,1), k-size(C,2))];
            lambda = [dvals; zeros(k-length(dvals),1)];
        end
        
        % Update V
        Vnew = U * C;
        [Vnew, ~] = qr(Vnew, 0);
        
        % Update conjugate directions P
        % Extract coefficients for W and P components
        col_start = size(V, 2) + 1;
        if ~isempty(W)
            col_end = col_start + size(W, 2) - 1;
            Cw = C(col_start:col_end, :);
            Pnew = W * Cw;
            col_start = col_end + 1;
        else
            Pnew = zeros(n, k);
        end
        
        if ~isempty(P)
            col_end = col_start + size(P, 2) - 1;
            if col_end <= size(C, 1)
                Cp = C(col_start:col_end, :);
                Pnew = Pnew + P * Cp;
            end
        end
        
        % Orthogonalize new P against new V
        if ~isempty(Pnew)
            Pnew = Pnew - Vnew * (Vnew' * Pnew);
            [Q, R_p, P_p] = qr(Pnew, 0);
            diag_R = abs(diag(R_p));
            valid_cols = diag_R > delta * max(diag_R);
            if any(valid_cols)
                P = Q(:, valid_cols);
            else
                P = [];
            end
        else
            P = [];
        end
        
        V = Vnew;
        
        % Compute new residuals
        if isa(A, 'function_handle')
            AV = A(V);
        else
            AV = A * V;
        end
        lambda = sum(V .* AV, 1).';
        R = AV - V .* lambda.';
        
        res = max(vecnorm(R, 2, 1));
        reshist(end+1) = res;
        it = it + 1;
    end
end

function Y = apply_T(Tfun, X)
    % Apply preconditioner function handle
    if isempty(X)
        Y = [];
    else
        Y = Tfun(X);
    end
end