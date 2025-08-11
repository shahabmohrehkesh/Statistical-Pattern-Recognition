function [n, x, m] = BME_gaussian(X_train, y_train, X_test, aprior)
    num_classes = length(unique(y_train));  
    x = []; m = [];
    for i = 1:num_classes
        x(i, :) = mean(X_train(y_train==i, :));  
        m(:, :, i) = cov(X_train(y_train==i, :));  
    end
    l = [];
    for i = 1:num_classes
        l(:, i) = mvnpdf(X_test, x(i, :), m(:, :, i));
    end
    l = l.*repelem(reshape(aprior, 1, []), size(X_test, 1), 1);
    [~, n] = max(l, [], 2);
end

