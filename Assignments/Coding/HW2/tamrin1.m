%% PART 1 KNN- Normalization on iris dataset 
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
%%
%3NN - leave one out - Normalization 
d3=zeros(3,2,150); % 1st column 3 nearest distance and 2nd column foe their number in x1
for j=1:150
    for i=1:150
       if i~= j
           d0=sqrt( (abs(x1(:,j)-x1(:,i))).' * inv(s2) * (abs(x1(:,j)-x1(:,i))) );
           if d0 < d3(1,1,j) || d3(1,1,j)==0
               d3(1,1,j)=d0;
               d3(1,2,j)=i;
           elseif d0 < d3(2,1,j) || d3(2,1,j)==0
               d3(2,1,j)=d0;
               d3(2,2,j)=i; 
           elseif d0 < d3(3,1,j) || d3(3,1,j)==0
               d3(3,1,j)=d0;
               d3(3,2,j)=i;   
           end
       end
    end
end

% count class of 3NN to pridict the class
VoteN3=zeros(3,150);
for j=1:150
  for i=1:3
   if d3(i,2,j) < 51              % check if nearest neighbor is from class 1
       VoteN3(1,j)=VoteN3(1,j)+1;
   elseif d3(i,2,j) < 101
       VoteN3(2,j)=VoteN3(2,j)+1;
   elseif d3(i,2,j) <= 150
       VoteN3(3,j)=VoteN3(3,j)+1;
   end
  end
end
%%
%2NN - leave one out - Normalization 
d2=zeros(2,2,150); % 1st column 3 nearest distance and 2nd column foe their number in x1
for j=1:150
    for i=1:150
       if i~= j
           d0=sqrt( (abs(x1(:,j)-x1(:,i))).' * inv(s2) * (abs(x1(:,j)-x1(:,i))) );
           if d0 < d2(1,1,j) || d2(1,1,j)==0
               d2(1,1,j)=d0;
               d2(1,2,j)=i;
           elseif d0 < d2(2,1,j) || d2(2,1,j)==0
               d2(2,1,j)=d0;
               d2(2,2,j)=i; 
           end
       end
    end
end

% count class of 2NN to pridict the class
VoteN2=zeros(3,150);
for j=1:150
  for i=1:2
   if d2(i,2,j) < 51              % check if nearest neighbor is from class 1
       VoteN2(1,j)=VoteN2(1,j)+1;
   elseif d2(i,2,j) < 101
       VoteN2(2,j)=VoteN2(2,j)+1;
   elseif d2(i,2,j) <= 150
       VoteN2(3,j)=VoteN2(3,j)+1;
   end
  end
end
%%
%1NN - leave one out - Normalization
d1=zeros(1,2,150); % 1st column for nearest distance and 2nd column for its number in x1
for j=1:150
    for i=1:150
       if i~= j
           d0=sqrt( (abs(x1(:,j)-x1(:,i))).' * inv(s2) * (abs(x1(:,j)-x1(:,i))) );
           if d0 < d1(1,1,j) || d1(1,1,j)==0
               d1(1,1,j)=d0;
               d1(1,2,j)=i;
           end
       end
    end
end

% count class of 1NN to pridict the class
VoteN1=zeros(3,150);
for j=1:150
   if d1(1,2,j) < 51              % check if nearest neighbor is from class 1
       VoteN1(1,j)=VoteN1(1,j)+1;
   elseif d1(1,2,j) < 101         % check if nearest neighbor is from class 2
       VoteN1(2,j)=VoteN1(2,j)+1;
   elseif d1(1,2,j) <= 150        % check if nearest neighbor is from class 3
       VoteN1(3,j)=VoteN1(3,j)+1;
  end
end
%% classification
%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN1);
%% confusion matrix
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

disp('1NN confusion matrix');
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

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN2);
clear pv;
pc=pc.';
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

disp('2NN confusion matrix');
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

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN3);
pc=pc.';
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

disp('3NN confusion matrix');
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

clear d2 ac actual_predict d0 d1 d3 i iris j n nx2 pc pv s2 t u2 VoteN1 VoteN2 VoteN3 w w1 w11 w12 w13 w2 w21 w22 w23 w3 w3 w31 w32 w33 x1

%% part 2  KNN- Normalization on liquid dataset

liq = importdata('Liquid-Data.txt',' '); 

ac=liq(:,1); %actual classes
x1=liq(:,2:7).';% data in 6*178

u2=sum(x1,2)/178;

nx2=x1-u2; %6*178
s2=zeros(6,6);
for j=1:178
    s2(:,:)= s2(:,:) + (nx2(:,j)*nx2(:,j).');
end
s2=s2/178;% cov of all data vectors size 6*6
%%
%3NN - leave one out - Normalization 
d3=zeros(3,2,178); % 1st column 3 nearest distance and 2nd column is their number in x1
for j=1:178
    for i=1:178
       if i~= j
           d0=sqrt( (abs(x1(:,j)-x1(:,i))).' * inv(s2) * (abs(x1(:,j)-x1(:,i))) );
           if d0 < d3(1,1,j) || d3(1,1,j)==0
               d3(1,1,j)=d0;
               d3(1,2,j)=i;
           elseif d0 < d3(2,1,j) || d3(2,1,j)==0
               d3(2,1,j)=d0;
               d3(2,2,j)=i; 
           elseif d0 < d3(3,1,j) || d3(3,1,j)==0
               d3(3,1,j)=d0;
               d3(3,2,j)=i;   
           end
       end
    end
end

% count class of 3NN to pridict the class
VoteN3=zeros(3,178);
rej=zeros(178,1);
for j=1:178
  for i=1:3
   if d3(i,2,j) < 60              % check if nearest neighbor is from class 1
       VoteN3(1,j)=VoteN3(1,j)+1;
   elseif d3(i,2,j) < 131         % check if nearest neighbor is from class 2
       VoteN3(2,j)=VoteN3(2,j)+1;
   elseif d3(i,2,j) <= 178        % check if nearest neighbor is from class 3
       VoteN3(3,j)=VoteN3(3,j)+1;
   end
  end
  %check for rejection
  if VoteN3(1,j)==VoteN3(2,j)
      if  VoteN3(2,j)==VoteN3(3,j)
          rej(j)=true;
      end
  end
end
%%
%2NN - leave one out - Normalization 
d2=zeros(2,2,178); % 1st column 2 nearest distance and 2nd column is their number in x1
for j=1:178
    for i=1:178
       if i~= j
           d0=sqrt( (abs(x1(:,j)-x1(:,i))).' * inv(s2) * (abs(x1(:,j)-x1(:,i))) );
           if d0 < d2(1,1,j) || d2(1,1,j)==0
               d2(1,1,j)=d0;
               d2(1,2,j)=i;
           elseif d0 < d2(2,1,j) || d2(2,1,j)==0
               d2(2,1,j)=d0;
               d2(2,2,j)=i;   
           end
       end
    end
end

% count class of 2NN to pridict the class
VoteN2=zeros(3,178);
for j=1:178
  for i=1:2
   if d2(i,2,j) < 60              % check if nearest neighbor is from class 1
       VoteN2(1,j)=VoteN2(1,j)+1;
   elseif d2(i,2,j) < 131         % check if nearest neighbor is from class 2
       VoteN2(2,j)=VoteN2(2,j)+1;
   elseif d2(i,2,j) <= 178        % check if nearest neighbor is from class 3
       VoteN2(3,j)=VoteN2(3,j)+1;
   end
  end
end
%%
%1NN - leave one out - Normalization 
d1=zeros(1,2,178); % 1st column 1 nearest distance and 2nd column is their number in x1
for j=1:178
    for i=1:178
       if i~= j
           d0=sqrt( (abs(x1(:,j)-x1(:,i))).' * inv(s2) * (abs(x1(:,j)-x1(:,i))) );
           if d0 < d1(1,1,j) || d1(1,1,j)==0
               d1(1,1,j)=d0;
               d1(1,2,j)=i; 
           end
       end
    end
end

% count class of 1NN to pridict the class
VoteN1=zeros(3,178);
for j=1:178
   if d1(1,2,j) < 60              % check if nearest neighbor is from class 1
       VoteN1(1,j)=VoteN1(1,j)+1;
   elseif d1(1,2,j) < 131         % check if nearest neighbor is from class 2
       VoteN1(2,j)=VoteN1(2,j)+1;
   elseif d1(1,2,j) <= 178        % check if nearest neighbor is from class 3
       VoteN1(3,j)=VoteN1(3,j)+1;
   end
end
%% find rejections
wr1=0;
wr2=0;
wr3=0;
for i=1:59
    if rej(i)==1
       wr1=wr1+1;
    end
end
for i=60:130
    if rej(i)==1
       wr2=wr2+1;
    end
end
for i=131:178
    if rej(i)==1
       wr3=wr3+1;
    end
end
%% confusion matrix

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN1);
clear pv;
pc=pc.';
n=[1:178,1];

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

disp('1NN confusion matrix');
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

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN2);
clear pv;
pc=pc.';
n=[1:178,1];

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

disp('2NN confusion matrix');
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

%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN3);
pc=pc.';
n=[1:178,1];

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

disp('3NN confusion matrix');
actual_predict={'w1';'w2';'w3'};
w1=[w11;w12;w13];
w2=[w21;w22;w23];
w3=[w31;w32;w33];
rejection=[wr1;wr2;wr3];
t=table(actual_predict,w1,w2,w3,rejection);
disp(t);

disp('error rate for class no.1 :');
disp(1-(w11/59));
disp('error rate for class no.2 :');
disp(1-(w22/71));
disp('error rate for class no.3 :');
disp(1-(w33/48));

clear d2 ac actual_predict d0 d1 d3 i iris j n nx1 nx2 pc pv s1 s2 t u1 u2 VoteN1 VoteN2 VoteN3 w w1 w11 w12 w13 w2 w21 w22 w23 w3 w3 w31 w32 w33  x z x1 liq rej rejection wr1 wr2 wr3

%% part 3 KNN- Normalization on Normal-Data dataset

training = importdata('Normal-Data-Training.txt',' '); 
x2=training(1:1000,2:3).';

u2=sum(x2,2)/1000;

s2=zeros(2,2);
for j=1:1000
s2=s2+( (x2(:,j)-u2)*(x2(:,j)-u2).' );
end
s2=s2/500;
%%
test = importdata('Normal-Data-Testing.txt',' '); 
ac=test(:,1);
x=test(:,2:3).';

%%
%3NN - leave one out - Normalization
d3=zeros(3,2,1000); % 1st column 3 nearest distance and 2nd column is their number in x
for j=1:1000
    for i=1:1000
       if i~= j
           d0=sqrt( (abs(x(:,j)-x2(:,i))).' * inv(s2) * (abs(x(:,j)-x2(:,i))) );
           if d0 < d3(1,1,j) || d3(1,1,j)==0
               d3(1,1,j)=d0;
               d3(1,2,j)=i;
           elseif d0 < d3(2,1,j) || d3(2,1,j)==0
               d3(2,1,j)=d0;
               d3(2,2,j)=i; 
           elseif d0 < d3(3,1,j) || d3(3,1,j)==0
               d3(3,1,j)=d0;
               d3(3,2,j)=i; 
           end
       end
    end
end

% count class of 3NN to pridict the class
VoteN3=zeros(2,1000);
for j=1:1000
  for i=1:2
   if d3(i,2,j) < 500              % check if nearest neighbor is from class 1
       VoteN3(1,j)=VoteN3(1,j)+1;
   else                            % check if nearest neighbor is from class 2
       VoteN3(2,j)=VoteN3(2,j)+1;
   end
  end
end
%%
%2NN - leave one out - Normalization 
d2=zeros(2,2,1000); % 1st column 2 nearest distance and 2nd column is their number in x
for j=1:1000
    for i=1:1000
       if i~= j
           d0=sqrt( (abs(x(:,j)-x2(:,i))).' * inv(s2) * (abs(x(:,j)-x2(:,i))) );
           if d0 < d2(1,1,j) || d2(1,1,j)==0
               d2(1,1,j)=d0;
               d2(1,2,j)=i;
           elseif d0 < d2(2,1,j) || d2(2,1,j)==0
               d2(2,1,j)=d0;
               d2(2,2,j)=i;   
           end
       end
    end
end

% count class of 2NN to pridict the class
VoteN2=zeros(2,1000);
rej=zeros(1000,1);
for j=1:1000
  for i=1:2
   if d2(i,2,j) < 500              % check if nearest neighbor is from class 1
       VoteN2(1,j)=VoteN2(1,j)+1;
   else                            % check if nearest neighbor is from class 2
       VoteN2(2,j)=VoteN2(2,j)+1;
   end
  end
    %check for rejection
  if VoteN2(1,j)==VoteN2(2,j)
          rej(j)=true;
  end
end
%%
%1NN - leave one out - Normalization 
d1=zeros(1,2,1000); % 1st column 1 nearest distance and 2nd column is their number in x
for j=1:1000
    for i=1:1000
       if i~= j
           d0=sqrt( (abs(x(:,j)-x2(:,i))).' * inv(s2) * (abs(x(:,j)-x2(:,i))) );
           if d0 < d1(1,1,j) || d1(1,1,j)==0
               d1(1,1,j)=d0;
               d1(1,2,j)=i;  
           end
       end
    end
end

% count class of 1NN to pridict the class
VoteN1=zeros(2,1000);
for j=1:1000
   if d1(1,2,j) < 500              % check if nearest neighbor is from class 1
       VoteN1(1,j)=VoteN1(1,j)+1;
   else                            % check if nearest neighbor is from class 2
       VoteN1(2,j)=VoteN1(2,j)+1;
   end
end
%% find rejections
wr1=0;
wr2=0;
for i=1:500
    if rej(i)==1
       wr1=wr1+1;
    end
end
for i=501:1000
    if rej(i)==1
       wr2=wr2+1;
    end
end
%% confusion matrix

%1NN
%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN1);
clear pv;
pc=pc.';
n=[1:1000,1];

w=pc(1:500,1)==ones(500,1);
w11=length(n(w));
w=pc(1:500,1)==2*ones(500,1);
w12=length(n(w));

w=pc(501:1000,1)==ones(500,1);
w21=length(n(w));
w=pc(501:1000,1)==2*ones(500,1);
w22=length(n(w));

disp('1NN confusion matrix');
actual_predict={'w1';'w2'};
w1=[w11;w12];
w2=[w21;w22];
t=table(actual_predict,w1,w2);
disp(t);

disp('error rate for class no.1 :');
disp(1-(w11/500));
disp('error rate for class no.2 :');
disp(1-(w22/500));

%2NN
%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN2);
clear pv;
pc=pc.';

w=pc(1:500,1)==ones(500,1);
w11=length(n(w));
w=pc(1:500,1)==2*ones(500,1);
w12=length(n(w));

w=pc(501:1000,1)==ones(500,1);
w21=length(n(w));
w=pc(501:1000,1)==2*ones(500,1);
w22=length(n(w));


disp('2NN confusion matrix');
actual_predict={'w1';'w2'};
w1=[w11;w12];
w2=[w21;w22];
rejection=[wr1;wr2];
t=table(actual_predict,w1,w2,rejection);
disp(t);

disp('error rate for class no.1 :');
disp(1-(w11/500));
disp('error rate for class no.2 :');
disp(1-(w22/500));


%3NN
%pc=predicted classes
%pv=value of predicted classes
[pv,pc]=max(VoteN3);
pc=pc.';

w=pc(1:500,1)==ones(500,1);
w11=length(n(w));
w=pc(1:500,1)==2*ones(500,1);
w12=length(n(w));

w=pc(501:1000,1)==ones(500,1);
w21=length(n(w));
w=pc(501:1000,1)==2*ones(500,1);
w22=length(n(w));

disp('3NN confusion matrix');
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
         t test training u1 u2 u3 VoteN1 VoteN2 VoteN3 w w1 w11 w12 w13 w2 w21 w22 w23 ...
         w3  w31 w32 w33  x z x1 x2 x3 liq rej rejection wr1 wr2 wr3
