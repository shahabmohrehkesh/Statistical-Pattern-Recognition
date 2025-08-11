%% part 1 MMD-Normalization on iris dataset
close all;
clear ;
clc
iris = importdata('Iris-Data.txt',' ');

ac=iris(:,1); %actual classes
x1=iris(:,2:5).';    % 4*150

u2=sum(x1,2)/150;

nx2=x1-u2; %4*150
s2=zeros(4,4);
for j=1:150
    s2(:,:)= s2(:,:) + (nx2(:,j)*nx2(:,j).');
end
s2=s2/150;% cov of all data vectors size 4*4

x(:,:,1)=x1(1:4,1:50); 
x(:,:,2)=x1(1:4,51:100); 
x(:,:,3)=x1(1:4,101:150); 


u1=sum(x,2)/50; 
%%
% MMD - leave one out - Normalization 
md=zeros(3,150);
for j=1:150
           md(1,j)=sqrt( (abs(x1(:,j)-u1(:,1,1))).' * inv(s2) * (abs(x1(:,j)-u1(:,1,1))) );
           md(2,j)=sqrt( (abs(x1(:,j)-u1(:,1,2))).' * inv(s2) * (abs(x1(:,j)-u1(:,1,2))) );
           md(3,j)=sqrt( (abs(x1(:,j)-u1(:,1,3))).' * inv(s2) * (abs(x1(:,j)-u1(:,1,3))) );
end
%%
% MMD classification 

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=min(md);
%%
% confusion matrix

pc=pc.';
n=[1:150,1];
% m=ac~=pc;
% mis=n(m);%mis index

w=pc(1:50,1)==ones(50,1);
w11=length(n(w));
w=pc(1:50,1)==2*ones(50,1);
w12=length(n(w));
w=pc(1:50,1)==3*ones(50,1);
w13=length(n(w));

w=pc(51:100,1)==ones(50,1);
w21=length(n(w));
w=pc(51:100,1)==2*ones(50,1);
w22=length(n(w));
w=pc(51:100,1)==3*ones(50,1);
w23=length(n(w));

w=pc(101:150,1)==ones(50,1);
w31=length(n(w));
w=pc(101:150,1)==2*ones(50,1);
w32=length(n(w));
w=pc(101:150,1)==3*ones(50,1);
w33=length(n(w));

disp('MMD confusion matrix');
actual_predict={'w1';'w2';'w3'};
w1=[w11;w12;w13];
w2=[w21;w22;w23];
w3=[w31;w32;w33];
t=table(actual_predict,w1,w2,w3);
disp(t);

disp('error rate for class no.1 :');
disp(1-(w11/50));
disp('error rate for class no.2 :');
disp(1-(w22/50));
disp('error rate for class no.3 :');
disp(1-(w33/50));

clear  ac actual_predict d0 d1 d2 d3 i iris j n nx1 nx2 pc pv s1 s2 s3 ...
         t test training u1 u2 u3 VoteN1 VoteN2 VoteN3 w w1 w11 w12 w13 w2 w21 w22 w23 ...
         w3  w31 w32 w33  x z x1 x2 x3 liq rej rejection wr1 wr2 wr3 md md
  

  %% part 2 MMD- Normalization on liquid dataset

  liq = importdata('Liquid-Data.txt',' '); 
ac=liq(:,1); %actual classes
x=liq(:,2:7).';% data in 6*178

u2=sum(x,2)/178;

nx2=x-u2; %6*178
s2=zeros(6,6);
for j=1:178
    s2(:,:)= s2(:,:) + (nx2(:,j)*nx2(:,j).');
end
s2=s2/178;% cov of all data vectors size 6*6

x1(:,:)=x(1:6,1:59);   % 6*59
x2(:,:)=x(1:6,60:130); % 6*71
x3(:,:)=x(1:6,131:178);% 6*48

u1=sum(x1,2)/59;
u2=sum(x2,2)/71;
u3=sum(x3,2)/48;
%%
% MMD - leave one out - Normalization
md=zeros(3,178);
for j=1:178
       md(1,j)=sqrt( (abs(x(:,j)-u1)).' * inv(s2) * (abs(x(:,j)-u1)) );
       md(2,j)=sqrt( (abs(x(:,j)-u2)).' * inv(s2) * (abs(x(:,j)-u2)) );
       md(3,j)=sqrt( (abs(x(:,j)-u3)).' * inv(s2) * (abs(x(:,j)-u3)) );
end

%%
% MMD classification 

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=min(md);
%%
% confusion matrix

pc=pc.';
n=[1:178,1];
% m=ac~=pc;
% mis=n(m);%mis index

w=pc(1:59,1)==ones(59,1);
w11=length(n(w));
w=pc(1:59,1)==2*ones(59,1);
w12=length(n(w));
w=pc(1:59,1)==3*ones(59,1);
w13=length(n(w));

w=pc(60:130,1)==ones(71,1);
w21=length(n(w));
w=pc(60:130,1)==2*ones(71,1);
w22=length(n(w));
w=pc(60:130,1)==3*ones(71,1);
w23=length(n(w));

w=pc(131:178,1)==ones(48,1);
w31=length(n(w));
w=pc(131:178,1)==2*ones(48,1);
w32=length(n(w));
w=pc(131:178,1)==3*ones(48,1);
w33=length(n(w));

disp('MMD confusion matrix');
actual_predict={'w1';'w2';'w3'};
w1=[w11;w12;w13];
w2=[w21;w22;w23];
w3=[w31;w32;w33];
t=table(actual_predict,w1,w2,w3);
disp(t);

disp('error rate for class no.1 :');
disp(1-(w11/59));
disp('error rate for class no.2 :');
disp(1-(w22/71));
disp('error rate for class no.3 :');
disp(1-(w33/48));

clear  ac actual_predict d0 d1 d2 d3 i iris j n nx1 nx2 pc pv s1 s2 s3 ...
         t test training u1 u2 u3 VoteN1 VoteN2 VoteN3 w w1 w11 w12 w13 w2 w21 w22 w23 ...
         w3  w31 w32 w33  x z x1 x2 x3 liq rej rejection wr1 wr2 wr3 md
     

 %% part 3 MMD- Normalization on Normal-Data dataset
 
 training = importdata('Normal-Data-Training.txt',' '); 
xt=training(1:1000,2:3).';

u2=sum(xt,2)/1000;

s2=zeros(2,2);
for j=1:1000
s2=s2+( (xt(:,j)-u2)*(xt(:,j)-u2).' );
end
s2=s2/500;
%%
test = importdata('Normal-Data-Testing.txt',' '); 
ac=test(:,1);
x=test(:,2:3).';


x1=training(1:500,2:3).';  
x2=training(501:1000,2:3).';


u1=sum(x1,2)/500;
u2=sum(x2,2)/500;

md=zeros(2,1000);
for j=1:1000
       md(1,j)=sqrt( (abs(xt(:,j)-u1)).' * inv(s2) * (abs(xt(:,j)-u1)) );
       md(2,j)=sqrt( (abs(xt(:,j)-u2)).' * inv(s2) * (abs(xt(:,j)-u2)) );
end;

%%
% MMD classification 

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=min(md);
%%
% confusion matrix

pc=pc.';
n=[1:1000,1];
% m=ac~=pc;
% mis=n(m);%mis index

w=pc(1:500,1)==ones(500,1);
w11=length(n(w));
w=pc(1:500,1)==2*ones(500,1);
w12=length(n(w));

w=pc(501:1000,1)==ones(500,1);
w21=length(n(w));
w=pc(501:1000,1)==2*ones(500,1);
w22=length(n(w));

disp('MMD confusion matrix');
actual_predict={'w1';'w2'};
w1=[w11;w12];
w2=[w21;w22];
t=table(actual_predict,w1,w2);
disp(t);

disp('error rate for class no.1 :');
disp(1-(w11/500));
disp('error rate for class no.2 :');
disp(1-(w22/500));

clear  ac actual_predict d0 d1 d2 d3 i iris j n nx1 nx2 pc pv s1 s2 s3 ...
         t test training u1 u2 u3 VoteN1 VoteN2 VoteN3 w w1 w11 w12 w13 ...
         w2 w21 w22 w23 w3  w31 w32 w33  x z x1 x2 x3 liq rej rejection wr1 wr2 wr3 md xt
 
