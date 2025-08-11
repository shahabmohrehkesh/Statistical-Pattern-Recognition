clc
clear
close all
%% a
N=1000;
m=[1 1;10 5;11 1]';
s1=[5 3;3 4];
s3=s1;
s2=s3;
S=zeros(2,2,3);
p=[1/3,1/3,1/3];
S(:,:,1)=s1;
S(:,:,2)=s1;
S(:,:,3)=s1;
[X4,y]=generate_gauss_classes(m,S,p,N);
plot_data(X4,y,m),title('Generated Data')
%% b
z_bayes=bayes_classifier(m,S,p,X4);
z_euclidean=euclidean_classifier(m,X4);
z_mahalanobis=mahalanobis_classifier(m,S,X4);
plot_data(X4,z_bayes,m),title('Bayesian Classification')
plot_data(X4,z_euclidean,m),title('Euclidean Classification')
plot_data(X4,z_mahalanobis,m),title('Mahalanobis Classification')
%% c
err_euclidean = (1-length(find(y==z_euclidean))/length(y));
disp(['Euclidean Classification Error : ',num2str(err_euclidean)])
 err_mahalanobis = (1-length(find(y==z_mahalanobis))/length(y));
 disp(['Mahalanobis Classification Error : ',num2str(err_mahalanobis)])
 err_bayesian = (1-length(find(y==z_bayes))/length(y));
  disp(['Bayesian Classification Error  : ',num2str(err_bayesian)])