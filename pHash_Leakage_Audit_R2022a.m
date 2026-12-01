function pHash_Leakage_Audit_R2022a
% MATLAB R2022a; Image Processing and Statistics toolboxes.
DATASET_DIR='data';
F=load('Final_Comparison_Features.mat','Y','imagePaths');
R=load('Final_Comparison_100Repeats_Results.mat','CVPartitions');
Y=string(F.Y(:)); paths=string(F.imagePaths(:)); N=numel(Y);
assert(numel(paths)==N && N==6170,'Unexpected dataset size/order.');
T=[0 4 8 12]; maxD=max(T); out='pHash_Audit';
if ~exist(out,'dir'), mkdir(out); end
% 64 AC coefficients, excluding DC, from upper-left 9x9 DCT block.
H=false(N,64); mask=false(9); mask(1:8,1:8)=true; mask(1,1)=false; mask(9,1)=true;
for i=1:N
    p=paths(i);
    if ~isfile(p)
        parts=split(replace(p,'\','/'),'/');
        assert(numel(parts)>=2,'Cannot resolve image path.');
        p=fullfile(DATASET_DIR,parts(end-1),parts(end));
    end
    assert(isfile(p),'Missing image: %s',char(p));
    paths(i)=p; I=imread(p);
    if size(I,3)==3, I=rgb2gray(I); end
    assert(ismatrix(I),'Unexpected image format.');
    A=dct2(imresize(im2double(I),[32 32])); A=A(1:9,1:9); v=A(mask);
    H(i,:)=v(:)' > median(v);
    if mod(i,500)==0, fprintf('Hash %d/%d\n',i,N); end
end
% All pairs, including different classes; only retain candidate pairs.
Icell=cell(N,1); Jcell=Icell; Dcell=Icell;
for i=1:N-1
    d=sum(xor(H(i+1:N,:),H(i,:)),2); j=find(d<=maxD);
    Icell{i}=repmat(uint32(i),numel(j),1); Jcell{i}=uint32(i+j); Dcell{i}=uint8(d(j));
end
I=double(vertcat(Icell{:})); J=double(vertcat(Jcell{:})); D=double(vertcat(Dcell{:}));
same=Y(I)==Y(J);
Pairs=table(I,J,D,same,paths(I),paths(J),Y(I),Y(J),'VariableNames',{'Image1','Image2','Hamming','SameClass','Path1','Path2','Label1','Label2'});
writetable(Pairs,fullfile(out,'CandidatePairs.csv'));
% Precompute sparse adjacency for each threshold and label scope.
A=cell(numel(T),2); pairCount=zeros(numel(T),2);
for t=1:numel(T)
 for s=1:2
    keep=D<=T(t); if s==2, keep=keep & same; end
    a=I(keep); b=J(keep); pairCount(t,s)=numel(a);
    A{t,s}=sparse([a;b],[b;a],ones(2*numel(a),1),N,N);
 end
end
P=R.CVPartitions; assert(iscell(P)&&numel(P)==100,'Expected 100 saved partitions.');
rows=zeros(100*10*numel(T)*2,9); k=0;
for r=1:numel(P)
 cv=P{r}; assert(cv.NumObservations==N && cv.NumTestSets==10,'Partition mismatch.');
 for f=1:10
    tr=training(cv,f); te=test(cv,f); assert(~any(tr&te)&&all(tr|te));
    for t=1:numel(T)
     for s=1:2
        B=A{t,s}; hits=B(te,tr)*ones(nnz(tr),1);
        k=k+1; rows(k,:)=[r f T(t) s nnz(te) nnz(hits) 100*nnz(hits)/nnz(te) sum(hits) pairCount(t,s)];
     end
    end
 end
 fprintf('Repeat %d/100\n',r);
end
Fold=array2table(rows,'VariableNames',{'Repeat','Fold','Threshold','ScopeID','TestN','ExposedTestN','ExposedPct','CrossPairs','DatasetPairs'});
scopes=["AllClasses";"SameClass"]; Fold.Scope=scopes(Fold.ScopeID);
writetable(Fold,fullfile(out,'FoldResults.csv'));
% Repeat-level pooled test exposure; each image tested once per repeat.
rr=zeros(100*numel(T)*2,7); k=0;
for r=1:100
 for t=1:numel(T)
  for s=1:2
   q=Fold.Repeat==r & Fold.Threshold==T(t) & Fold.ScopeID==s;
   n=sum(Fold.TestN(q)); assert(n==N); e=sum(Fold.ExposedTestN(q));
   k=k+1; rr(k,:)=[r T(t) s n e 100*e/n sum(Fold.CrossPairs(q))];
  end
 end
end
Rep=array2table(rr,'VariableNames',{'Repeat','Threshold','ScopeID','TestN','ExposedTestN','ExposedPct','CrossPairs'}); Rep.Scope=scopes(Rep.ScopeID);
writetable(Rep,fullfile(out,'RepeatResults.csv'));
z=zeros(numel(T)*2,8); k=0;
for t=1:numel(T)
 for s=1:2
  q=Rep.Threshold==T(t)&Rep.ScopeID==s; v=Rep.ExposedPct(q);
  k=k+1; z(k,:)=[T(t) s pairCount(t,s) nnz(sum(A{t,s},2)) mean(v) std(v) min(v) max(v)];
 end
end
Summary=array2table(z,'VariableNames',{'Threshold','ScopeID','CandidatePairs','ImagesWithCandidate','MeanExposurePct','StdExposurePct','MinExposurePct','MaxExposurePct'}); Summary.Scope=scopes(Summary.ScopeID);
writetable(Summary,fullfile(out,'Summary.csv')); disp(Summary);
save(fullfile(out,'Audit.mat'),'H','paths','Y','Pairs','Fold','Rep','Summary','T','-v7.3');
end
