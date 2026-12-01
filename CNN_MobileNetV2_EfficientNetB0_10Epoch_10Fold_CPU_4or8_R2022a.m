%% MobileNetV2 + EfficientNet-B0 | 10 epochs | 10-fold CV | MATLAB R2022a
% One repeat of the EXACT original 10-fold partitions (repeat 1).
% Each fold starts from the original ImageNet-pretrained network.
% Resume is per model/fold; previous 5-epoch checkpoints are NOT reused.
clear; clc;

%% SETTINGS
DATASET_DIR = 'data'; % Change to 'data' if that is your dataset folder
FEATURE_FILE = 'Final_Comparison_Features.mat';
RESULT_FILE = 'Final_Comparison_100Repeats_Results.mat';
MODEL_IDS = {'mobilenetv2','efficientnetb0'};
MODEL_NAMES = {'MobileNetV2','EfficientNet-B0'};
PRETRAINED_FILES = {'mobilenetv2_pretrained.mat','efficientnetb0_pretrained.mat'};
NUM_CLASSES = 17;
REPEAT_ID = 1;
NUM_FOLDS = 10;
EPOCHS = 10;
MINI_BATCH = 32;
LEARNING_RATE = 1e-4;
EXECUTION = 'cpu'; % Force CPU; thread limit below applies to CPU execution
CPU_THREADS = 8; % Set to 4 or 8; upper bound, not guaranteed physical core utilization
FREEZE_BACKBONE = false; % false: fine-tune full network; true: train new head only
BASE_SEED = 2026;
CHECKPOINT_DIR = 'CNN_2Models_10Epoch_10Fold_Checkpoints';
OUTPUT_PREFIX = 'CNN_2Models_10Epoch_10Fold';
SAVE_FOLD_MODELS = false; % true: saves all 20 large trained networks
SAVE_FIRST_FOLD_MODELS = true; % saves two models for later inference tests

%% CPU THREAD CONFIGURATION (MATLAB R2022a)
assert(ismember(CPU_THREADS,[4 8]),'CPU_THREADS must be 4 or 8.');
oldThreadLimit = maxNumCompThreads;
threadCleanup = onCleanup(@() maxNumCompThreads(oldThreadLimit));
maxNumCompThreads(CPU_THREADS);
fprintf('CPU training requested | MATLAB thread limit: %d | previous limit: %d\n', ...
    maxNumCompThreads,oldThreadLimit);
fprintf(['Note: This limits MATLAB computational threads; it does not guarantee ' ...
    'that trainNetwork will occupy exactly %d physical cores.\n'],CPU_THREADS);

%% VALIDATE INPUTS
assert(isfolder(DATASET_DIR),'Dataset folder not found: %s',DATASET_DIR);
assert(isfile(FEATURE_FILE) && isfile(RESULT_FILE), 'Feature/CV MAT files missing.');
for m=1:2
    assert(isfile(PRETRAINED_FILES{m}),'Missing pretrained MAT: %s',PRETRAINED_FILES{m});
end
F = load(FEATURE_FILE,'Y','imagePaths');
R = load(RESULT_FILE,'CVPartitions');
assert(isfield(F,'Y') && isfield(F,'imagePaths'), ...
    'Feature MAT must contain Y and imagePaths in the same order as CVPartitions.');
assert(isfield(R,'CVPartitions') && numel(R.CVPartitions)>=REPEAT_ID, ...
    'CVPartitions unavailable for selected repeat.');
Y = double(F.Y(:)); N = numel(Y);
assert(all(ismember(Y,1:NUM_CLASSES)), 'Y must contain class labels 1..17.');
paths = cellstr(string(F.imagePaths(:)));
assert(numel(paths)==N,'imagePaths and Y have different lengths.');
for i=1:N
    if ~isfile(paths{i})
        [~,stem,ext] = fileparts(paths{i});
        paths{i} = fullfile(DATASET_DIR,num2str(Y(i)),[stem ext]);
    end
    assert(isfile(paths{i}),'Missing image at index %d: %s',i,paths{i});
    [parent,~,~] = fileparts(paths{i});
    [~,folder] = fileparts(parent);
    assert(strcmp(folder,num2str(Y(i))), ...
        'Image path/class mismatch at index %d: %s',i,paths{i});
end
cv = R.CVPartitions{REPEAT_ID};
assert(cv.NumObservations==N && cv.NumTestSets==NUM_FOLDS, ...
    'Saved CV partition is not a 10-fold partition of these images.');
if ~isfolder(CHECKPOINT_DIR), mkdir(CHECKPOINT_DIR); end

% Protect against mixing incompatible runs in the same checkpoint folder.
config = struct('modelIds',{MODEL_IDS},'pretrainedFiles',{PRETRAINED_FILES}, ...
    'numClasses',NUM_CLASSES,'repeatId',REPEAT_ID,'numFolds',NUM_FOLDS, ...
    'epochs',EPOCHS,'batchSize',MINI_BATCH,'learningRate',LEARNING_RATE, ...
    'freezeBackbone',FREEZE_BACKBONE,'baseSeed',BASE_SEED, ...
    'numSamples',N,'labelVector',Y);
configPath = fullfile(CHECKPOINT_DIR,'configuration.mat');
if isfile(configPath)
    T = load(configPath,'config');
    assert(isequaln(T.config,config), ...
        'Checkpoint configuration mismatch. Choose a NEW CHECKPOINT_DIR.');
else
    save(configPath,'config','-v7.3');
end

%% TRAIN EACH MODEL ON EACH FOLD
for m=1:numel(MODEL_IDS)
    fprintf('\n========== %s ==========',MODEL_NAMES{m});
    fprintf('\n');
    for f=1:NUM_FOLDS
        tr = training(cv,f);
        te = test(cv,f);
        trainIndices = find(tr);
        testIndices = find(te);
        foldPath = fullfile(CHECKPOINT_DIR, ...
            sprintf('%s_repeat%02d_fold%02d.mat',MODEL_IDS{m},REPEAT_ID,f));
        if isfile(foldPath)
            T = load(foldPath,'testIndices','yPred','trueLabels','epochs');
            assert(isequal(T.testIndices(:),testIndices(:)) && T.epochs==EPOCHS, ...
                'Checkpoint indices or epoch count mismatch: %s',foldPath);
            assert(isequal(T.trueLabels(:),Y(testIndices)), ...
                'Checkpoint labels mismatch: %s',foldPath);
            fprintf('RESUME: %s fold %d/%d\n',MODEL_NAMES{m},f,NUM_FOLDS);
            continue;
        end

        rng(BASE_SEED + 100000*m + 1000*REPEAT_ID + f,'twister');
        dsTrain = imageDatastore(paths(trainIndices));
        dsTrain.Labels = categorical(Y(trainIndices),1:NUM_CLASSES);
        dsTest = imageDatastore(paths(testIndices));
        dsTest.Labels = categorical(Y(testIndices),1:NUM_CLASSES);

        Z = load(PRETRAINED_FILES{m},'net');
        assert(isfield(Z,'net'),'Pretrained MAT must contain variable net.');
        base = Z.net;
        assert(isa(base,'DAGNetwork') || isa(base,'SeriesNetwork'), ...
            'Expected DAGNetwork or SeriesNetwork.');
        inputSize = base.Layers(1).InputSize;
        graph = layerGraph(base);
        [learnableName,className,learnableLayer] = findOutputLayers(base);
        if FREEZE_BACKBONE
            graph = freezeLearnableLayers(graph);
        end
        if isa(learnableLayer,'nnet.cnn.layer.FullyConnectedLayer')
            newLayer = fullyConnectedLayer(NUM_CLASSES, ...
                'Name',[learnableName '_17class'], ...
                'WeightLearnRateFactor',10,'BiasLearnRateFactor',10);
        elseif isa(learnableLayer,'nnet.cnn.layer.Convolution2DLayer')
            newLayer = convolution2dLayer(learnableLayer.FilterSize,NUM_CLASSES, ...
                'Name',[learnableName '_17class'], ...
                'Stride',learnableLayer.Stride, ...
                'Padding',learnableLayer.PaddingSize, ...
                'WeightLearnRateFactor',10,'BiasLearnRateFactor',10);
        else
            error('Unsupported final learnable layer: %s',class(learnableLayer));
        end
        graph = replaceLayer(graph,learnableName,newLayer);
        graph = replaceLayer(graph,className, ...
            classificationLayer('Name',[className '_17class']));

        % IMPORTANT: same preprocessing at training and inference.
        augTrain = augmentedImageDatastore(inputSize(1:2),dsTrain, ...
            'ColorPreprocessing','gray2rgb');
        augTest = augmentedImageDatastore(inputSize(1:2),dsTest, ...
            'ColorPreprocessing','gray2rgb');

        opts = trainingOptions('adam', ...
            'InitialLearnRate',LEARNING_RATE, ...
            'MaxEpochs',EPOCHS, ...
            'MiniBatchSize',MINI_BATCH, ...
            'Shuffle','every-epoch', ...
            'ExecutionEnvironment',EXECUTION, ...
            'Verbose',true,'VerboseFrequency',50,'Plots','none');
        fprintf('TRAIN %s | repeat %d | fold %d/%d | %d train / %d test\n', ...
            MODEL_NAMES{m},REPEAT_ID,f,NUM_FOLDS,numel(trainIndices),numel(testIndices));
        timer = tic;
        [trainedNet,trainInfo] = trainNetwork(augTrain,graph,opts);
        syncGPU(EXECUTION);
        trainSeconds = toc(timer);

        timer = tic;
        yPredCategorical = classify(trainedNet,augTest, ...
            'MiniBatchSize',MINI_BATCH,'ExecutionEnvironment',EXECUTION);
        syncGPU(EXECUTION);
        predictSeconds = toc(timer);
        yPred = str2double(string(yPredCategorical(:)));
        trueLabels = Y(testIndices);
        assert(numel(yPred)==numel(testIndices) && ...
            all(isfinite(yPred) & ismember(yPred,1:NUM_CLASSES)), ...
            'Predictions are not valid class labels 1..17.');
        C = confusionmat(trueLabels,yPred,'Order',(1:NUM_CLASSES)');
        [acc,prec,rec,f1,bal] = metricsFromConfusion(C);
        counts = accumarray(yPred,1,[NUM_CLASSES 1]);
        numPredictedClasses = nnz(counts);
        fprintf('DONE %s fold %d | Acc %.3f%% | MacroF1 %.4f | classes %d/17 | train %.1fs | test %.1fs\n', ...
            MODEL_NAMES{m},f,100*acc,f1,numPredictedClasses,trainSeconds,predictSeconds);
        if numPredictedClasses==1
            warning('%s fold %d predicts only class %d.', ...
                MODEL_NAMES{m},f,find(counts>0,1));
        end

        if SAVE_FIRST_FOLD_MODELS && f==1
            benchmarkNet = trainedNet;
            benchmarkModelName = MODEL_NAMES{m};
            benchmarkModelId = MODEL_IDS{m};
            benchmarkTestIndices = testIndices;
            benchmarkInputSize = inputSize;
            benchmarkPreprocessing = 'augmentedImageDatastore gray2rgb resize';
            save(sprintf('CNN_10Epoch_%s_Fold1.mat',MODEL_IDS{m}), ...
                'benchmarkNet','benchmarkModelName','benchmarkModelId', ...
                'benchmarkTestIndices','benchmarkInputSize', ...
                'benchmarkPreprocessing','-v7.3');
        end
        if SAVE_FOLD_MODELS
            save(fullfile(CHECKPOINT_DIR, ...
                sprintf('%s_fold%02d_network.mat',MODEL_IDS{m},f)), ...
                'trainedNet','-v7.3');
        end
        epochs = EPOCHS;
        % Write only complete folds, to a temporary MAT then rename.
        tmpPath = [foldPath '.tmp.mat'];
        save(tmpPath,'testIndices','trainIndices','trueLabels','yPred', ...
            'C','acc','prec','rec','f1','bal','counts','numPredictedClasses', ...
            'trainSeconds','predictSeconds','epochs','trainInfo','-v7.3');
        [ok,msg] = movefile(tmpPath,foldPath,'f');
        assert(ok,'Could not finalize fold checkpoint: %s',msg);
        clear trainedNet base graph augTrain augTest dsTrain dsTest Z trainInfo;
    end
end

%% COMBINE OUT-OF-FOLD PREDICTIONS, EXPORT TABLES
Model = strings(numel(MODEL_IDS),1);
Accuracy_percent = zeros(numel(MODEL_IDS),1);
MacroPrecision = zeros(numel(MODEL_IDS),1);
MacroRecall = zeros(numel(MODEL_IDS),1);
MacroF1 = zeros(numel(MODEL_IDS),1);
BalancedAccuracy = zeros(numel(MODEL_IDS),1);
MeanFoldAccuracy_percent = zeros(numel(MODEL_IDS),1);
StdFoldAccuracy_percent = zeros(numel(MODEL_IDS),1);
MeanFoldMacroF1 = zeros(numel(MODEL_IDS),1);
StdFoldMacroF1 = zeros(numel(MODEL_IDS),1);
TotalTrainingSeconds = zeros(numel(MODEL_IDS),1);
TotalTestSeconds = zeros(numel(MODEL_IDS),1);
FoldRows = cell(numel(MODEL_IDS)*NUM_FOLDS,11);
row = 0;
for m=1:numel(MODEL_IDS)
    oofPred = nan(N,1);
    foldAcc = zeros(NUM_FOLDS,1);
    foldF1 = zeros(NUM_FOLDS,1);
    for f=1:NUM_FOLDS
        foldPath = fullfile(CHECKPOINT_DIR, ...
            sprintf('%s_repeat%02d_fold%02d.mat',MODEL_IDS{m},REPEAT_ID,f));
        T = load(foldPath);
        assert(all(isnan(oofPred(T.testIndices))), ...
            'Test folds overlap; cannot aggregate out-of-fold predictions.');
        oofPred(T.testIndices) = T.yPred;
        foldAcc(f) = 100*T.acc;
        foldF1(f) = T.f1;
        TotalTrainingSeconds(m) = TotalTrainingSeconds(m)+T.trainSeconds;
        TotalTestSeconds(m) = TotalTestSeconds(m)+T.predictSeconds;
        row = row+1;
        FoldRows(row,:) = {string(MODEL_NAMES{m}),f,numel(T.testIndices), ...
            100*T.acc,T.prec,T.rec,T.f1,T.bal,T.numPredictedClasses, ...
            T.trainSeconds,T.predictSeconds};
    end
    assert(all(isfinite(oofPred)), ...
        'Some images are missing out-of-fold predictions.');
    C = confusionmat(Y,oofPred,'Order',(1:NUM_CLASSES)');
    [acc,prec,rec,f1,bal] = metricsFromConfusion(C);
    Model(m) = string(MODEL_NAMES{m});
    Accuracy_percent(m) = 100*acc;
    MacroPrecision(m) = prec;
    MacroRecall(m) = rec;
    MacroF1(m) = f1;
    BalancedAccuracy(m) = bal;
    MeanFoldAccuracy_percent(m) = mean(foldAcc);
    StdFoldAccuracy_percent(m) = std(foldAcc);
    MeanFoldMacroF1(m) = mean(foldF1);
    StdFoldMacroF1(m) = std(foldF1);
    writematrix(C,sprintf('%s_Confusion_%s.csv',OUTPUT_PREFIX,MODEL_IDS{m}));
    save(sprintf('%s_OOF_%s.mat',OUTPUT_PREFIX,MODEL_IDS{m}), ...
        'oofPred','Y','C','foldAcc','foldF1');
end
Summary = table(Model,Accuracy_percent,MacroPrecision,MacroRecall,MacroF1, ...
    BalancedAccuracy,MeanFoldAccuracy_percent,StdFoldAccuracy_percent, ...
    MeanFoldMacroF1,StdFoldMacroF1,TotalTrainingSeconds,TotalTestSeconds);
FoldResults = cell2table(FoldRows,'VariableNames', ...
    {'Model','Fold','N_Test','Accuracy_percent','MacroPrecision', ...
     'MacroRecall','MacroF1','BalancedAccuracy','PredictedClasses', ...
     'TrainSeconds','TestSeconds'});
disp(Summary);
writetable(Summary,[OUTPUT_PREFIX '_Summary.csv']);
writetable(FoldResults,[OUTPUT_PREFIX '_PerFold.csv']);
save([OUTPUT_PREFIX '_Results.mat'],'Summary','FoldResults','config','-v7.3');
fprintf('\n10-FOLD CV COMPLETED for both models.\n');

%% LOCAL FUNCTIONS
function [learnableName,className,learnableLayer] = findOutputLayers(net)
    layers = net.Layers;
    learnableName = ''; className = ''; learnableLayer = [];
    for k=numel(layers):-1:1
        if isempty(className) && ...
                isa(layers(k),'nnet.cnn.layer.ClassificationOutputLayer')
            className = layers(k).Name;
        end
        if isempty(learnableName) && ...
                (isa(layers(k),'nnet.cnn.layer.FullyConnectedLayer') || ...
                 isa(layers(k),'nnet.cnn.layer.Convolution2DLayer'))
            learnableName = layers(k).Name;
            learnableLayer = layers(k);
        end
    end
    assert(~isempty(learnableName) && ~isempty(className), ...
        'Cannot identify output layers.');
end

function graph = freezeLearnableLayers(graph)
    layers = graph.Layers;
    for k=1:numel(layers)
        layer = layers(k);
        changed = false;
        if isprop(layer,'WeightLearnRateFactor')
            layer.WeightLearnRateFactor=0; changed=true;
        end
        if isprop(layer,'BiasLearnRateFactor')
            layer.BiasLearnRateFactor=0; changed=true;
        end
        if isprop(layer,'ScaleLearnRateFactor')
            layer.ScaleLearnRateFactor=0; changed=true;
        end
        if isprop(layer,'OffsetLearnRateFactor')
            layer.OffsetLearnRateFactor=0; changed=true;
        end
        if changed, graph=replaceLayer(graph,layer.Name,layer); end
    end
end

function syncGPU(execution)
    if ~strcmpi(execution,'cpu') && gpuDeviceCount>0
        wait(gpuDevice);
    end
end

function [accuracy,macroPrecision,macroRecall,macroF1,balancedAccuracy] = metricsFromConfusion(C)
    C = double(C);
    TP = diag(C);
    precision = TP./max(sum(C,1)',1);
    recall = TP./max(sum(C,2),1);
    f1 = 2*precision.*recall./max(precision+recall,eps);
    accuracy = sum(TP)/sum(C(:));
    macroPrecision = mean(precision);
    macroRecall = mean(recall);
    macroF1 = mean(f1);
    balancedAccuracy = macroRecall;
end
