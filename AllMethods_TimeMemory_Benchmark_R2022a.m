function AllMethods_TimeMemory_Benchmark_R2022a(method,phase)
% Run from dataset working directory. phase: prepare, time, memory.
if nargin<1, method=12; end
if nargin<2, phase='time'; end
maxNumCompThreads(8); profile off;
root='Benchmark12'; if ~isfolder(root), mkdir(root); end
names={'Histogram','LBP','OriginalLBiP','MS3','MS5','MS7','MS9','MS5_MS7','MS5_MS9','MS7_MS9','MS5_MS7_MS9','MS1280'};
% Preserve original comparison: LBP and LBiP include GrayHist.
sets={1,[1 2],[1 3],[1 4],[1 5],[1 6],[1 7],[1 5 6],[1 5 7],[1 6 7],[1 5 6 7],[1 4 5 6 7]};
fields={'GrayHist','LBPHist','OrigLBiP','MS3','MS5','MS7','MS9'};
s=sets{method}; d=256*numel(s); name=names{method}; base=fullfile(root,name);
B=32; runs=3; if strcmp(phase,'memory'), runs=1; end
if strcmp(phase,'prepare')
 F=load('Final_Comparison_Features.mat','Y','imagePaths',fields{s}); R=load('Final_Comparison_100Repeats_Results.mat','CVPartitions');
 Y=double(F.Y(:)); cv=R.CVPartitions{1}; tr=training(cv,1); te=test(cv,1); idx=find(te); assert(numel(idx)==617);
 X=[]; for k=s, X=[X F.(fields{k})]; end %#ok<AGROW>
 ref=X(te,:); truth=Y(te); paths=cellstr(string(F.imagePaths(te))); paths=paths(:);
 for j=1:numel(idx)
  if ~isfile(paths{j}), [~,a,b]=fileparts(paths{j}); paths{j}=fullfile('PlantDataset',num2str(truth(j)),[a b]); end
  assert(isfile(paths{j}),'Missing image: %s',paths{j});
  paths{j}=char(java.io.File(paths{j}).getCanonicalPath());
 end
 rng(2026,'twister'); t=templateSVM('KernelFunction','polynomial','PolynomialOrder',3,'KernelScale','auto','BoxConstraint',1,'Standardize',true);
 if method==12 && isfile('MSLBiP_CubicSVM_Trained.mat')
  M=load('MSLBiP_CubicSVM_Trained.mat'); assert(isfield(M,'te') && isequal(M.te(:),te(:)),'Saved SVM fold mismatch'); mdl=compact(M.mdl);
 else
  mdl=compact(fitcecoc(X(tr,:),Y(tr),'Learners',t,'Coding','onevsone','ClassNames',(1:17)'));
 end
 assert(numel(mdl.PredictorNames)==d); save([base '_model.mat'],'mdl','-v7.3'); save([base '_data.mat'],'idx','truth','paths','ref'); return
end
assert(ismember(phase,{'time','memory'}));
% Load only test metadata and reference; no full training matrix in inference.
D=load([base '_data.mat']); n=numel(D.idx); assert(n==617);
marker=[base '_phase.txt']; if strcmp(phase,'memory'), mark(marker,'baseline'); pause(1); end
M=load([base '_model.mat']); mdl=M.mdl; clear M;
if strcmp(phase,'memory'), mark(marker,'loaded'); pause(1); end
% Warm up with one complete batch, matching measured batch size.
Z=zeros(B,d); for j=1:B, Z(j,:)=extract(imread(D.paths{j}),s); end; predict(mdl,Z); clear Z;
if strcmp(phase,'memory'), mark(marker,'warm'); pause(1); mark(marker,'inference'); end
read=zeros(runs,1); feat=read; cls=read; total=read; err=0; pred=zeros(n,1);
for r=1:runs
 tAll=tic;
 for a=1:B:n
  ids=a:min(a+B-1,n); Z=zeros(numel(ids),d);
  for j=1:numel(ids)
   t=tic; I=imread(D.paths{ids(j)}); read(r)=read(r)+toc(t);
   t=tic; Z(j,:)=extract(I,s); feat(r)=feat(r)+toc(t);
  end
  t=tic; p=predict(mdl,Z); cls(r)=cls(r)+toc(t); pred(ids)=double(p);
  % Reference check performed outside timed run below, not here.
 end
 total(r)=toc(tAll);
end
if strcmp(phase,'memory'), mark(marker,'done'); pause(1); end
% Validate all 617 vectors outside timing and monitored inference.
for j=1:n, x=extract(imread(D.paths{j}),s); err=max(err,max(abs(x-D.ref(j,:)))); end
assert(err==0,'Feature mismatch: %.17g',err);
C=confusionmat(D.truth,pred,'Order',(1:17)'); tp=diag(C); f1=mean(2*tp./max(sum(C,1)'+sum(C,2),1));
f=dir([base '_model.mat']); Model=string(name); Dimension=d; Accuracy_percent=100*mean(pred==D.truth); MacroF1=f1;
Read_ms=1000*median(read)/n; Feature_ms=1000*median(feat)/n; Classifier_ms=1000*median(cls)/n; EndToEnd_ms=1000*median(total)/n; Throughput=1000/EndToEnd_ms; ModelFile_MiB=f.bytes/2^20; Feature_KiB=d*8/1024; BatchFeature_KiB=B*Feature_KiB;
T=table(Model,Dimension,n,B,runs,Accuracy_percent,MacroF1,Read_ms,Feature_ms,Classifier_ms,EndToEnd_ms,Throughput,ModelFile_MiB,Feature_KiB,BatchFeature_KiB,err);
writetable(T,[base '_' phase '_summary.csv']); writetable(table(D.idx,D.truth,pred,'VariableNames',{'ImageIndex','TrueLabel','PredLabel'}),[base '_' phase '_pred.csv']); disp(T);
end
function mark(path,value)
f=fopen(path,'w'); assert(f>=0); fprintf(f,'%s',value); fclose(f);
end
function x=extract(I,s)
if ndims(I)==3 && size(I,3)==3, G=rgb2gray(I); else, G=I; end; G=uint8(G); x=zeros(1,256*numel(s));
for j=1:numel(s)
 k=s(j);
 switch k
 case 1, h=normHist(histcounts(G(:),0:256));
 case 2, h=weighted(G,1,[-1 -1;-1 0;-1 1;0 1;1 1;1 0;1 -1;0 -1],2.^(7:-1:0));
 case 3
 W=[0 0 0 0 1 0 0 0 0;0 0 0 1 2 1 0 0 0;0 0 1 3 6 3 1 0 0;0 1 4 10 20 10 4 1 0;1 8 15 35 0 35 15 8 1;0 1 4 10 20 10 4 1 0;0 0 1 3 6 3 1 0 0;0 0 0 1 2 1 0 0 0;0 0 0 0 1 0 0 0 0];
 [dy,dx]=find(W>0); h=weighted(G,4,[dy-5 dx-5],W(W>0));
 otherwise, [o,w]=getWeights(k-3); h=weighted(G,k-3,o,w);
 end
 x((j-1)*256+(1:256))=h;
end
end
function h=weighted(G,r,o,w)
[R,C]=size(G); if R<=2*r || C<=2*r, h=normHist(zeros(1,256)); return; end
rows=r+1:R-r; cols=r+1:C-r; center=G(rows,cols); response=zeros(size(center),'uint16');
for k=1:numel(w), response=response+uint16(w(k)).*uint16(G(rows+o(k,1),cols+o(k,2))>center); end
response=min(response,uint16(255)); h=normHist(histcounts(response(:),-0.5:1:255.5));
end
function [offsets,weights]=getWeights(radius)
 persistent offCache weightCache
 if isempty(offCache), offCache=cell(1,4); weightCache=cell(1,4); end
 if isempty(offCache{radius})
  order=2*radius; b=zeros(1,order+1);
  for k=0:order, b(k+1)=nchoosek(order,k); end
  off=zeros(0,2); raw=zeros(0,1);
  for dy=-radius:radius
   for dx=-radius:radius
    if dy==0 && dx==0, continue; end
    if abs(dy)+abs(dx)<=radius
     off(end+1,:)=[dy dx]; %#ok<AGROW>
     raw(end+1,1)=b(dy+radius+1)*b(dx+radius+1); %#ok<AGROW>
    end
   end
  end
  w=max(1,round(raw*(255/sum(raw))));
  while sum(w)>255
   [~,ii]=max(w); if w(ii)>1, w(ii)=w(ii)-1; else, break; end
  end
  offCache{radius}=off; weightCache{radius}=w;
 end
 offsets=offCache{radius}; weights=weightCache{radius};
end
function h=normHist(h)
 h=double(h(:)'); h=h/(sum(h)+eps); h=sqrt(h); h=h/(norm(h,2)+eps);
end
