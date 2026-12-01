%% MobileNetV2 and EfficientNet-B0 trained CNNs | same CV fold | CPU
% MATLAB R2022a. Loads FINETUNED networks, never ImageNet input networks.
% Measures full classify(augmentedImageDatastore) pipeline including IO/resize.
clear; clc;
FEATURE_FILE='Final_Comparison_Features.mat';
RESULT_FILE='Final_Comparison_100Repeats_Results.mat';
DATASET_DIR='data';
REPEAT_ID=1; FOLD_ID=1; BATCH_SIZE=32; RUNS=3;
EXECUTION='cpu'; CPU_THREADS=1;
MODEL_FILES={'CNN_10Epoch_mobilenetv2_Fold1.mat', ...
             'CNN_10Epoch_efficientnetb0_Fold1.mat'};
MODEL_NAMES={'MobileNetV2','EfficientNet-B0'};
PREFIX='CNN_Trained_617';
assert(isfile(FEATURE_FILE)&&isfile(RESULT_FILE),'Missing CV input');
assert(FOLD_ID==1,'These saved benchmark model files are fold 1 only. For other folds save matching trained networks.');
F=load(FEATURE_FILE,'Y','imagePaths'); R=load(RESULT_FILE,'CVPartitions');
Y=double(F.Y(:)); N=numel(Y);
cv=R.CVPartitions{REPEAT_ID}; assert(cv.NumObservations==N,'CV size mismatch');
idx=find(test(cv,FOLD_ID)); n=numel(idx);
paths=cellstr(string(F.imagePaths(:)));
for j=1:n
 i=idx(j);
 if ~isfile(paths{i})
  [~,stem,ext]=fileparts(paths{i}); paths{i}=fullfile(DATASET_DIR,num2str(Y(i)),[stem ext]);
 end
 assert(isfile(paths{i}),'Image missing: %s',paths{i});
end
oldThreads=maxNumCompThreads; cleanupObj=onCleanup(@() maxNumCompThreads(oldThreads));
maxNumCompThreads(CPU_THREADS);
Rows=cell(numel(MODEL_FILES),1);
for m=1:numel(MODEL_FILES)
 assert(isfile(MODEL_FILES{m}),'Trained CNN missing: %s',MODEL_FILES{m});
 T=load(MODEL_FILES{m});
 assert(isfield(T,'benchmarkNet'),'Expected benchmarkNet in %s',MODEL_FILES{m});
 net=T.benchmarkNet;
 assert(isa(net,'DAGNetwork')||isa(net,'SeriesNetwork'),'Expected trained DAGNetwork/SeriesNetwork');
 assert(isfield(T,'benchmarkTestIndices'),'Missing saved test indices');
 assert(isequal(T.benchmarkTestIndices(:),idx(:)),'CNN model test fold differs from selected CV fold');
 if isfield(T,'benchmarkInputSize'), inputSize=T.benchmarkInputSize;
 else, inputSize=net.Layers(1).InputSize; end
 % Match training exactly: augmentedImageDatastore resize and gray2rgb.
 ds=imageDatastore(paths(idx)); ds.Labels=categorical(Y(idx),1:17);
 aug=augmentedImageDatastore(inputSize(1:2),ds,'ColorPreprocessing','gray2rgb');
 % JIT warm-up on a small independent datastore (not timed).
 dsWarm=imageDatastore(paths(idx(1:min(2,n))));
 augWarm=augmentedImageDatastore(inputSize(1:2),dsWarm,'ColorPreprocessing','gray2rgb');
 classify(net,augWarm,'MiniBatchSize',BATCH_SIZE,'ExecutionEnvironment',EXECUTION);
 elapsed=zeros(RUNS,1); pred=[];
 for rep=1:RUNS
  reset(aug);
  t=tic;
  y=classify(net,aug,'MiniBatchSize',BATCH_SIZE,'ExecutionEnvironment',EXECUTION);
  elapsed(rep)=toc(t);
  if rep>1, assert(isequal(y(:),pred(:)),'Predictions changed across runs'); end
  pred=y(:);
  fprintf('%s run %d/%d: %.3f ms/image\n',MODEL_NAMES{m},rep,RUNS,1000*elapsed(rep)/n);
 end
 p=str2double(string(pred));
 assert(all(isfinite(p))&&all(ismember(p,1:17)),'Class labels not numeric 1..17');
 C=confusionmat(Y(idx),p,'Order',(1:17)');
 accuracy=100*sum(diag(C))/sum(C(:));
 tp=diag(C); prec=tp./max(sum(C,1)',1); rec=tp./max(sum(C,2),1);
 macroF1=mean(2*prec.*rec./max(prec+rec,eps));
 Model=string(MODEL_NAMES{m}); N_Test=n; BatchSize=BATCH_SIZE; Runs=RUNS;
 EndToEnd_ms_per_image=1000*median(elapsed)/n;
 Accuracy_percent=accuracy; MacroF1=macroF1;
 Rows{m}=table(Model,N_Test,BatchSize,Runs,EndToEnd_ms_per_image,Accuracy_percent,MacroF1);
 Detail=table(idx,Y(idx),p,'VariableNames',{'ImageIndex','TrueLabel','PredLabel'});
 writetable(Detail,sprintf('%s_%s_PerImage.csv',PREFIX,regexprep(MODEL_NAMES{m},'[^a-zA-Z0-9]','')));
 save(sprintf('%s_%s_Results.mat',PREFIX,regexprep(MODEL_NAMES{m},'[^a-zA-Z0-9]','')), ...
  'C','idx','pred','elapsed','Detail','-v7.3');
 clear net T ds aug dsWarm augWarm;
end
Summary=vertcat(Rows{:}); disp(Summary);
writetable(Summary,[PREFIX '_Summary.csv']);
save([PREFIX '_Summary.mat'],'Summary','-v7.3');
fprintf('Saved %s_Summary.csv\n',PREFIX);
