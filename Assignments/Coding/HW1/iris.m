%% Iris Dataset
clc; 
clearvars;
close all;

load('Iris-Data.txt');
y_Iris = Iris_Data(:, 1);  % bordare labelha
Iris_Data(:, 1) = [];    % nemoonehaye amoozeshi Iris
N_Iris = size(Iris_Data, 1);  % tedad nemomoonehaye amoozeshi
aprior = [1/3 1/3 1/3];
y_hat = [];
Misclassified_Iris = [];
sn1=[];
sd1=[];
for i = 1:N_Iris
    ind = 1:N_Iris; 
    ind(i) = [];
    X = Iris_Data(ind, :); 
    y = y_Iris(ind);
    [y_hat(i, 1), x, m] = BME_gaussian(X, y, Iris_Data(i, :), aprior);
    if y_hat(i)~=y_Iris(i)
        sd = y_Iris(i);  % shomareh class dorost
        sn = y_hat(i);  % shomareh class pishbiniye nadorost
        Misclassified_Iris = [Misclassified_Iris; [i, sd, sn, ...
            log(aprior(sd)*mvnpdf(Iris_Data(i, :), x(sd, :), m(:, :, sd))), ...
            log(aprior(sn)*mvnpdf(Iris_Data(i, :), x(sn, :), m(:, :, sn)))]];
        sd1=[sd1,sd];
        sn1=[sn1,sn];
    end
end
display(Misclassified_Iris);
for x=1:numel(sd1)
    display(['sample  ' num2str(Misclassified_Iris(x)) '   from class  ' num2str(sn1(x)) '  incorrectly classified to class  ' num2str(sd1(x)) '  with g true' num2str(Misclassified_Iris(x,4)) ' and g mis=' num2str(Misclassified_Iris(x,5))  ]);
    x=x+1;
end
accuracy_Iris = sum(y_hat==y_Iris)/N_Iris*100;
[~, x_Iris_1, m_Iris_1] = BME_gaussian(Iris_Data(2:N_Iris, :), ...
    y_Iris(2:N_Iris), Iris_Data(1, :), [1/3 1/3 1/3]);
x_Iris_1 = x_Iris_1';

display(accuracy_Iris);

cm_Iris = confusionmat(y_hat, y_Iris);  % matris Confusion 
class_error_Iris = []; 
for i = 1:3
    class_error_Iris(i) = sum(cm_Iris(i, setdiff(1:end, i)))/sum(cm_Iris(i, :));
end
confusionchart(cm_Iris)