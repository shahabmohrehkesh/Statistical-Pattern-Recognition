%% Normal Dataset
clc; clearvars; close all;
load('Normal-Data-Testing.txt');
load('Normal-Data-Training.txt');
aprior = [1/2 1/2];
y_Normal_tr = Normal_Data_Training(:, 1);  % bordare labelha
Normal_Data_Training(:, 1) = [];  % nemoonehaye amoozeshi 
N_Normal = size(Normal_Data_Training, 1); % tedad nemomoonehaye amoozeshi
y_Normal_te = Normal_Data_Testing(:, 1);   % bordare labelha
Normal_Data_Testing(:, 1) = [];

[y_hat, x, m] = BME_gaussian(Normal_Data_Training, y_Normal_tr, ...
    Normal_Data_Testing, aprior);
accuracy_Normal = sum(y_hat==y_Normal_te)/N_Normal*100;

display(accuracy_Normal)


X = [Normal_Data_Training; Normal_Data_Testing];
gscatter(X(:, 1), X(:, 2), [y_Normal_tr; y_Normal_te]);       hold on;         
plot(Normal_Data_Testing(y_hat~=y_Normal_te, 1), ...
    Normal_Data_Testing(y_hat~=y_Normal_te, 2), 'ms', 'markersize',7);
legend({'Class 1', 'Class 2', 'Misclassified test samples'});
xlabel('x_1'); ylabel('x_2');
title('Training and Test Normal Data');
figure()
cm_Normal = confusionmat(y_hat, y_Normal_te);  % matris Confusion 
confusionchart(cm_Normal);

