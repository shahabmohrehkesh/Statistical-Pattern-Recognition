%% Liquid Dataset
clc; clearvars; close all;
load('Liquid-Data.txt');
y_Liquid = Liquid_Data(:, 1);  
Liquid_Data(:, 1) = [];  
N_Liquid = size(Liquid_Data, 1);  

aprior = [1/3 1/3 1/3];
y_hat = []; 
Misclassified_Liquid = [];
sn1=[];
sd1=[];
for i = 1:N_Liquid
    ind = 1:N_Liquid; ind(i) = [];
    X = Liquid_Data(ind, :);
    y = y_Liquid(ind);
    [y_hat(i, 1), x, m] = BME_gaussian(X, y, Liquid_Data(i, :), aprior);
    if y_hat(i)~=y_Liquid(i)
        sd = y_Liquid(i);  
        sn = y_hat(i);  
        Misclassified_Liquid = [Misclassified_Liquid; [i, sd, sn, ...
            log(aprior(sd)*mvnpdf(Liquid_Data(i, :), x(sd, :), m(:, :, sd))), ...
            log(aprior(sn)*mvnpdf(Liquid_Data(i, :), x(sn, :), m(:, :, sn)))]];
        sd1=[sd1,sd];
        sn1=[sn1,sn];
    end
end

display(Misclassified_Liquid);
for x=1:numel(sd1)
    display(['sample  ' num2str(Misclassified_Liquid(x)) '   from class  ' num2str(sn1(x)) '  incorrectly classified to class  ' num2str(sd1(x))...
        '  with g true' num2str(Misclassified_Liquid(x,4)) ' and g mis=' num2str(Misclassified_Liquid(x,5))  ]);
    x=x+1;
end
accuracy_Liquid = sum(y_hat==y_Liquid)/N_Liquid*100;

[~, x_Liquid_1, m_Liquid_1] = BME_gaussian(Liquid_Data(2:N_Liquid, :), ...
    y_Liquid(2:N_Liquid), Liquid_Data(1, :), [1/3 1/3 1/3]);
x_Liquid_1 = x_Liquid_1';
display(accuracy_Liquid)
cm_Liquid = confusionmat(y_hat, y_Liquid);  % matris Confusion 
class_error_Liquid = []; 
for i = 1:3
    class_error_Liquid(i) = sum(cm_Liquid(i, setdiff(1:end, i)))/sum(cm_Liquid(i, :));
end
confusionchart(cm_Liquid)
