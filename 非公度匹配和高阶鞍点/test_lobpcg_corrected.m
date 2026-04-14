function test_lobpcg_corrected()
% TEST_LOBPCG_CORRECTED Test the corrected LOBPCG implementation
%
% This script tests the lobpcg_corrected function with a simple symmetric matrix
% and compares results with MATLAB's built-in eigs function.

    fprintf('Testing corrected LOBPCG implementation...\n\n');
    
    % Create test matrix (same as in demo_lobpcg_precond.m)
    n = 100;  % smaller size for faster testing
    d = (1:n).';
    e = ones(n-1,1);
    lower = [e; 0];
    upper = [0; e];
    A = spdiags([lower d upper], [-1 0 1], n, n);
    
    % Compute reference eigenvalues using MATLAB's eigs
    fprintf('Computing reference eigenvalues using eigs...\n');
    k = 5;
    [V_ref, D_ref] = eigs(A, k, 'smallestabs');
    lambda_ref = diag(D_ref);
    
    % Set up preconditioners
    diagA = full(diag(A));
    T1 = @(x) A \ x;           % Exact solve (expensive but accurate)
    T2 = @(x) x ./ diagA;      % Diagonal preconditioner
    T3 = @(x) x;               % No preconditioner
    
    % Initial guess
    rng(1);
    V0 = randn(n, k);
    [V0, ~] = qr(V0, 0);
    
    % Test parameters
    tol = 1e-8;
    maxit = 1000;
    
    % Test with different preconditioners
    preconditioners = {T1, T2, T3};
    precond_names = {'Exact Solve', 'Diagonal', 'None'};
    
    for i = 1:length(preconditioners)
        fprintf('\nTesting with %s preconditioner...\n', precond_names{i});
        
        try
            [lambda, V, it, reshist] = lobpcg_corrected(A, preconditioners{i}, V0, tol, maxit);
            
            % Check convergence
            final_res = reshist(end);
            fprintf('  Iterations: %d\n', it);
            fprintf('  Final residual: %.2e\n', final_res);
            fprintf('  Converged: %s\n', tf_to_str(final_res <= tol));
            
            % Compare with reference
            if length(lambda) == k
                % Sort both arrays for comparison
                [lambda_sorted, idx_lambda] = sort(lambda);
                [lambda_ref_sorted, idx_ref] = sort(lambda_ref);
                
                % Compute relative error
                rel_error = norm(lambda_sorted - lambda_ref_sorted) / norm(lambda_ref_sorted);
                fprintf('  Relative error vs reference: %.2e\n', rel_error);
                
                % Display computed eigenvalues
                fprintf('  Computed eigenvalues: ');
                fprintf('%.6f ', lambda_sorted);
                fprintf('\n');
                fprintf('  Reference eigenvalues: ');
                fprintf('%.6f ', lambda_ref_sorted);
                fprintf('\n');
            else
                fprintf('  Warning: Only %d eigenvalues computed instead of %d\n', length(lambda), k);
            end
            
        catch ME
            fprintf('  Error: %s\n', ME.message);
        end
    end
    
    fprintf('\nTest completed.\n');
end

function str = tf_to_str(tf)
    if tf
        str = 'Yes';
    else
        str = 'No';
    end
end