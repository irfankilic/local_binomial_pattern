 clc; clear; close all;
% MS-LBiP COMPLETE 15-COMBINATION ABLATION -- 100 x 10-fold CV
% Requires Final_Comparison_Features.mat.
% Every configuration includes GrayHist; only MS3/MS5/MS7/MS9 combination changes.
F='Final_Comparison_Features.mat'; Kfold=10; R=100; seed=2026; Cn=17;
assert(isfile(F),'Final_Comparison_Features.mat not found.');
load(F,'GrayHist','MS3','MS5','MS7','MS9','Y'); Y=Y(:); N=numel(Y);
assert(all([size(GrayHist,1),size(MS3,1),size(MS5,1),size(MS7,1),size(MS9,1)]==N),'Cache dimensions differ.');
mask=[1 0 0 0;0 1 0 0;0 0 1 0;0 0 0 1;1 1 0 0;1 0 1 0;1 0 0 1;0 1 1 0;0 1 0 1;0 0 1 1;1 1 1 0;1 1 0 1;1 0 1 1;0 1 1 1;1 1 1 1];
names={'Gray+MS3';'Gray+MS5';'Gray+MS7';'Gray+MS9';'Gray+MS3+MS5';'Gray+MS3+MS7';'Gray+MS3+MS9';'Gray+MS5+MS7';'Gray+MS5+MS9';'Gray+MS7+MS9';'Gray+MS3+MS5+MS7';'Gray+MS3+MS5+MS9';'Gray+MS3+MS7+MS9';'Gray+MS5+MS7+MS9';'Gray+MS3+MS5+MS7+MS9'};
S={MS3,MS5,MS7,MS9}; nc=15; X=cell(nc,1);
for c=1:nc
 X{c}=GrayHist;
 for s=1:4,if mask(c,s),X{c}=[X{c} S{s}];end,end %#ok<AGROW>
end
dims=cellfun(@(z)size(z,2),X)'; nsc=sum(mask,2);
fprintf('Loaded %d samples. No descriptor extraction will be repeated.\n',N);
for c=1:nc,fprintf('%2d | %4d-D | %s\n',c,dims(c),names{c});end
A=zeros(R,nc);P=A;Rc=A;G=A;F1=A; Conf=cell(R,nc); CV=cell(R,1);
for rep=1:R
 rng(seed+rep-1,'twister'); cv=cvpartition(Y,'KFold',Kfold); CV{rep}=cv;
 fprintf('\nREPEAT %d/%d\n',rep,R);
 for c=1:nc
  yt=[];yp=[];
  for f=1:Kfold
   tr=training(cv,f);te=test(cv,f);
   t=templateSVM('KernelFunction','polynomial','PolynomialOrder',3,'KernelScale','auto','BoxConstraint',1,'Standardize',true);
   mdl=fitcecoc(X{c}(tr,:),Y(tr),'Learners',t,'Coding','onevsone','ClassNames',(1:Cn)');
   pr=predict(mdl,X{c}(te,:));yt=[yt;Y(te)];yp=[yp;pr]; %#ok<AGROW>
  end
  cm=confusionmat(yt,yp,'Order',(1:Cn)');Conf{rep,c}=cm;
  [A(rep,c),P(rep,c),Rc(rep,c),G(rep,c),F1(rep,c)]=mets(cm);
  fprintf('%2d/%2d %-27s Acc %.4f | F1 %.4f\n',c,nc,names{c},100*A(rep,c),100*F1(rep,c));
 end
end
Configuration=string(names);Summary=table(Configuration,nsc,dims,mask(:,1),mask(:,2),mask(:,3),mask(:,4),mean(A)'*100,std(A)'*100,mean(P)'*100,std(P)'*100,mean(Rc)'*100,std(Rc)'*100,mean(G)'*100,std(G)'*100,mean(F1)'*100,std(F1)'*100,'VariableNames',{'Configuration','NumScales','FeatureDim','Use_MS3','Use_MS5','Use_MS7','Use_MS9','Accuracy_Mean','Accuracy_Std','Precision_Mean','Precision_Std','Recall_Mean','Recall_Std','GMean_Mean','GMean_Std','F1_Mean','F1_Std'});
disp(Summary);writetable(Summary,'MS_LBiP_15Scale_Ablation_100Repeats_Summary.csv');
Ranked=sortrows(Summary,'Accuracy_Mean','descend');disp(Ranked);writetable(Ranked,'MS_LBiP_15Scale_Ablation_100Repeats_Ranked.csv');

% Paired tests: each reduced configuration vs full 3+5+7+9.
full=15; nb=14;Comparison=strings(nb,1);MeanDifference_pp=zeros(nb,1);MedianDifference_pp=zeros(nb,1);CI95_Lower=zeros(nb,1);CI95_Upper=zeros(nb,1);Wilcoxon_p=zeros(nb,1);SignedRank=zeros(nb,1);Cohen_dz=zeros(nb,1);RankBiserial_r=zeros(nb,1);FullWins=zeros(nb,1);BaselineWins=zeros(nb,1);Ties=zeros(nb,1);
for j=1:nb
 D=100*(A(:,full)-A(:,j));Comparison(j)=string(names{j})+" vs FULL";
 MeanDifference_pp(j)=mean(D);MedianDifference_pp(j)=median(D);
 [Wilcoxon_p(j),~,st]=signrank(A(:,full),A(:,j));SignedRank(j)=st.signedrank;
 if std(D)>0,Cohen_dz(j)=mean(D)/std(D);else,Cohen_dz(j)=NaN;end
 rng(15000+j);bm=zeros(10000,1);for b=1:10000,ix=randi(R,R,1);bm(b)=mean(D(ix));end
 ci=prctile(bm,[2.5 97.5]);CI95_Lower(j)=ci(1);CI95_Upper(j)=ci(2);
 dn=D(D~=0);if isempty(dn),RankBiserial_r(j)=0;else,rr=tiedrank(abs(dn));wp=sum(rr(dn>0));wm=sum(rr(dn<0));RankBiserial_r(j)=(wp-wm)/(wp+wm);end
 FullWins(j)=sum(D>0);BaselineWins(j)=sum(D<0);Ties(j)=sum(D==0);
end
PairedVsFull=table(Comparison,MeanDifference_pp,MedianDifference_pp,CI95_Lower,CI95_Upper,Wilcoxon_p,SignedRank,Cohen_dz,RankBiserial_r,FullWins,BaselineWins,Ties);
disp(PairedVsFull);writetable(PairedVsFull,'MS_LBiP_15Scale_Ablation_100Repeats_PairedVsFull.csv');

% Leave-one-scale-out: remove MS3/MS5/MS7/MS9 respectively.
idx=[14 13 12 11];RemovedScale=["MS3";"MS5";"MS7";"MS9"];MeanAccuracyDrop_pp=zeros(4,1);MedianAccuracyDrop_pp=zeros(4,1);CI95_Lower=zeros(4,1);CI95_Upper=zeros(4,1);Wilcoxon_p=zeros(4,1);Cohen_dz=zeros(4,1);FullWins=zeros(4,1);ReducedWins=zeros(4,1);Ties=zeros(4,1);
for j=1:4
 D=100*(A(:,full)-A(:,idx(j)));MeanAccuracyDrop_pp(j)=mean(D);MedianAccuracyDrop_pp(j)=median(D);Wilcoxon_p(j)=signrank(A(:,full),A(:,idx(j)));
 if std(D)>0,Cohen_dz(j)=mean(D)/std(D);else,Cohen_dz(j)=NaN;end
 rng(17000+j);bm=zeros(10000,1);for b=1:10000,ix=randi(R,R,1);bm(b)=mean(D(ix));end;ci=prctile(bm,[2.5 97.5]);CI95_Lower(j)=ci(1);CI95_Upper(j)=ci(2);
 FullWins(j)=sum(D>0);ReducedWins(j)=sum(D<0);Ties(j)=sum(D==0);
end
LeaveOneScaleOut=table(RemovedScale,MeanAccuracyDrop_pp,MedianAccuracyDrop_pp,CI95_Lower,CI95_Upper,Wilcoxon_p,Cohen_dz,FullWins,ReducedWins,Ties);
disp(LeaveOneScaleOut);writetable(LeaveOneScaleOut,'MS_LBiP_LeaveOneScaleOut_100Repeats.csv');

Accuracy=A;MacroPrecision=P;MacroRecall=Rc;GMean=G;MacroF1=F1;
save('MS_LBiP_15Scale_Ablation_100Repeats_Results.mat','Summary','Ranked','PairedVsFull','LeaveOneScaleOut','Accuracy','MacroPrecision','MacroRecall','GMean','MacroF1','Conf','CV','names','mask','dims','nsc','Kfold','R','seed','-v7.3');
fprintf('\nFINISHED. All CSV/MAT outputs saved.\n');

function [a,p,r,g,f]=mets(C)
C=double(C);TP=diag(C);FP=sum(C,1)'-TP;FN=sum(C,2)-TP;TN=sum(C(:))-TP-FP-FN;
pp=TP./(TP+FP+eps);rr=TP./(TP+FN+eps);sp=TN./(TN+FP+eps);ff=2.*pp.*rr./(pp+rr+eps);gg=sqrt(rr.*sp);
a=sum(TP)/sum(C(:));p=mean(pp);r=mean(rr);g=mean(gg);f=mean(ff);
end
