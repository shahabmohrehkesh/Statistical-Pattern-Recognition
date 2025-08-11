function w = logistic_discrimination(X, Y, lr, max_iteration)
    if nargin<4
        if nargin < 3
            % learning rate
            lr = 0.01;
        end
        max_iteration = 5000;
    end
    X_aug = [X, ones([size(X,1), 1])];
    w = normrnd(0, 1, [3,1]);
    cov_tol = 1e-8;
    iteration = 1;
    while iteration < max_iteration
        delta_w = zeros([3, 1]);
        for j=1:3
            sum = 0;
            for i=1:size(X_aug,1)
                sum = sum + (Y(i) - logsig(w'*X_aug(i,:)'))*X_aug(i,j);
            end
            delta_w(j) = lr*sum;
        end
        if max(abs(delta_w), [], 'all') < cov_tol
           
            break;
        end
        w = w + delta_w;
        iteration = iteration + 1;
    end
    fprintf('finished in %d steps.\n', iteration);
    disp('weights:');
    w
end