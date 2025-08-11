
rng(1);
N1=10;

w1= dlmread('text1.txt');
w2= dlmread('text2.txt');

X=[w1 w2]';

plot(w1(1,:),w1(2,:),'r.')
hold on
plot(w2(1,:),w2(2,:),'b.')
legend('class2','class1')

y1(1:10)=-1;
y2(1:10)=+1;
Y=[y1 y2 ;y1 y2]';

W=randn(1,2);

 t=-6:.1:6;
 line=(W(1)/W(2))*t;
 plot(t,line,'b' )

W=inv(X'*X)*(sum(X.*Y)');

hold on
t=-0.2:.1:0.2;
line=(W(1)/W(2))*t;
plot(w1(1,:),w1(2,:),'r.')
hold on
plot(w2(1,:),w2(2,:),'b.')
legend('class2','class1')
hold on
plot(t,line,'c' )



