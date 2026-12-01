clc;
clear;
close all;

% ============================================================
% FINAL FAIR COMPARISON - 100 REPEATS
% Histogram vs LBP vs corrected original LBiP vs MS-LBiP
%
% IMPORTANT:
%   Feature extraction is performed ONLY ONCE and cached in:
%       Final_Comparison_Features.mat
%
%   On later runs, descriptors are loaded directly from this MAT file.
%
% Evaluation:
%   100 repeats x stratified 10-fold CV
%   Identical CV partitions for ALL methods
%   Cubic SVM + one-vs-one ECOC
%
% M1 Histogram        = Gray histogram                  256-D
% M2 LBP + Histogram  = Gray + conventional LBP        512-D
% M3 LBiP + Histogram = Gray + corrected original LBiP 512-D
% M4 MS-LBiP          = Gray + generalized 3/5/7/9     1280-D
%
% NOTE:
% M3 uses the original corrected 9x9 LBiP weights.
% M4 uses the generalized multi-scale binomial weighting of the
% current MS-LBiP implementation. Its 9x9 component is not identical
% to the original LBiP operator.
% ============================================================

DATASET_DIR = '';   % <<< CHANGE THIS ONLY IF CACHE DOES NOT EXIST

FEATURE_FILE = 'Final_Comparison_Features.mat';

numClasses = 17;
numFolds   = 10;
numRepeats = 100;
baseSeed   = 2026;

% ============================================================
% 1. LOAD CACHED FEATURES OR EXTRACT THEM ONCE
% ============================================================

if isfile(FEATURE_FILE)

    fprintf('\n============================================\n');
    fprintf('Loading cached descriptors...\n');
    fprintf('File: %s\n',FEATURE_FILE);
    fprintf('No image feature extraction will be repeated.\n');
    fprintf('============================================\n\n');

    load(FEATURE_FILE, ...
        'GrayHist','LBPHist','OrigLBiP', ...
        'MS3','MS5','MS7','MS9','Y');

    N = size(GrayHist,1);

else

    fprintf('\nFeature cache not found.\n');
    fprintf('Descriptors will be extracted ONCE and saved.\n\n');

    % --------------------------------------------------------
    % Read image paths and labels
    % --------------------------------------------------------
    imagePaths = {};
    Y = [];

    for c = 1:numClasses

        classDir = fullfile(DATASET_DIR,num2str(c));

        assert(isfolder(classDir), ...
            'Class folder not found: %s',classDir);

        exts = {'*.jpg','*.jpeg','*.png','*.bmp','*.tif','*.tiff'};
        files = [];

        for k = 1:numel(exts)
            files = [files; dir(fullfile(classDir,exts{k}))]; %#ok<AGROW>
        end

        [~,ord] = sort({files.name});
        files = files(ord);

        for k = 1:numel(files)
            imagePaths{end+1,1} = ...
                fullfile(files(k).folder,files(k).name); %#ok<SAGROW>
            Y(end+1,1) = c; %#ok<SAGROW>
        end
    end

    N = numel(imagePaths);
    fprintf('Total images: %d\n',N);
    assert(N>0,'No images found.');

    % --------------------------------------------------------
    % Allocate descriptors
    % --------------------------------------------------------
    GrayHist = zeros(N,256);
    LBPHist  = zeros(N,256);
    OrigLBiP = zeros(N,256);

    MS3 = zeros(N,256);
    MS5 = zeros(N,256);
    MS7 = zeros(N,256);
    MS9 = zeros(N,256);

    fprintf('\nExtracting descriptors ONCE...\n');

    % --------------------------------------------------------
    % Extract descriptors
    % --------------------------------------------------------
    for n = 1:N

        I = imread(imagePaths{n});

        if ndims(I)==3 && size(I,3)==3
            G = rgb2gray(I);
        else
            G = I;
        end

        G = uint8(G);

        GrayHist(n,:) = normalizeHist( ...
            histcounts(double(G(:)),0:256));

        LBPHist(n,:) = conventionalLBP(G);

        OrigLBiP(n,:) = originalLBiP9(G);

        MS3(n,:) = generalizedLBiP(G,1);
        MS5(n,:) = generalizedLBiP(G,2);
        MS7(n,:) = generalizedLBiP(G,3);
        MS9(n,:) = generalizedLBiP(G,4);

        if mod(n,100)==0 || n==N
            fprintf('  %d / %d\n',n,N);
        end
    end

    fprintf('\nSaving descriptor cache...\n');

    save(FEATURE_FILE, ...
        'GrayHist','LBPHist','OrigLBiP', ...
        'MS3','MS5','MS7','MS9','Y','imagePaths','-v7.3');

    fprintf('Saved: %s\n\n',FEATURE_FILE);
end

fprintf('Number of samples loaded: %d\n',N);

% ============================================================
% 2. BUILD FOUR FEATURE CONFIGURATIONS
% ============================================================

X = cell(4,1);

X{1} = GrayHist;
X{2} = [GrayHist LBPHist];
X{3} = [GrayHist OrigLBiP];
X{4} = [GrayHist MS3 MS5 MS7 MS9];

methodNames = {
    'Histogram + Cubic SVM'
    'LBP + Histogram + Cubic SVM'
    'Corrected LBiP + Histogram + Cubic SVM'
    'MS-LBiP + Cubic SVM'
};

numMethods = numel(X);

% ============================================================
% 3. RESULT ARRAYS
% ============================================================

Accuracy       = zeros(numRepeats,numMethods);
MacroPrecision = zeros(numRepeats,numMethods);
MacroRecall    = zeros(numRepeats,numMethods);
GMean          = zeros(numRepeats,numMethods);
MacroF1        = zeros(numRepeats,numMethods);

Confusions   = cell(numRepeats,numMethods);
CVPartitions = cell(numRepeats,1);

% ============================================================
% 4. 100 REPEATS x 10-FOLD CV
% ============================================================

fprintf('\n============================================\n');
fprintf('Starting 100 x 10-fold CV\n');
fprintf('Methods: %d\n',numMethods);
fprintf('============================================\n');

for r = 1:numRepeats

    % Same partition is used for all four methods in this repeat.
    rng(baseSeed+r-1,'twister');

    cv = cvpartition(Y,'KFold',numFolds);
    CVPartitions{r} = cv;

    fprintf('\n============================================\n');
    fprintf('REPEAT %d / %d\n',r,numRepeats);
    fprintf('============================================\n');

    for m = 1:numMethods

        yTrueAll = [];
        yPredAll = [];

        for f = 1:numFolds

            tr = training(cv,f);
            te = test(cv,f);

            svmTemplate = templateSVM( ...
                'KernelFunction','polynomial', ...
                'PolynomialOrder',3, ...
                'KernelScale','auto', ...
                'BoxConstraint',1, ...
                'Standardize',true);

            mdl = fitcecoc( ...
                X{m}(tr,:),Y(tr), ...
                'Learners',svmTemplate, ...
                'Coding','onevsone', ...
                'ClassNames',(1:numClasses)');

            pred = predict(mdl,X{m}(te,:));

            yTrueAll = [yTrueAll; Y(te)]; %#ok<AGROW>
            yPredAll = [yPredAll; pred]; %#ok<AGROW>
        end

        C = confusionmat( ...
            yTrueAll,yPredAll, ...
            'Order',(1:numClasses)');

        Confusions{r,m} = C;

        [Accuracy(r,m), ...
         MacroPrecision(r,m), ...
         MacroRecall(r,m), ...
         GMean(r,m), ...
         MacroF1(r,m)] = multiclassMetrics(C);

        fprintf('%-42s Acc = %.4f %% | F1 = %.4f %%\n', ...
            methodNames{m}, ...
            100*Accuracy(r,m), ...
            100*MacroF1(r,m));
    end
end

% ============================================================
% 5. FINAL SUMMARY
% ============================================================

Method = string(methodNames);

Summary = table( ...
    Method, ...
    mean(Accuracy,1)'*100, std(Accuracy,0,1)'*100, ...
    mean(MacroPrecision,1)'*100, std(MacroPrecision,0,1)'*100, ...
    mean(MacroRecall,1)'*100, std(MacroRecall,0,1)'*100, ...
    mean(GMean,1)'*100, std(GMean,0,1)'*100, ...
    mean(MacroF1,1)'*100, std(MacroF1,0,1)'*100, ...
    'VariableNames',{ ...
    'Method', ...
    'Accuracy_Mean','Accuracy_Std', ...
    'Precision_Mean','Precision_Std', ...
    'Recall_Mean','Recall_Std', ...
    'GMean_Mean','GMean_Std', ...
    'F1_Mean','F1_Std'});

fprintf('\n\n================ FINAL 100-REPEAT SUMMARY ================\n');
disp(Summary);

writetable(Summary, ...
    'Final_Comparison_100Repeats_Summary.csv');

% ============================================================
% 6. PAIRED ACCURACY COMPARISONS
% ============================================================

baselineIdx = [1 2 3];
nComp = numel(baselineIdx);

Comparison          = strings(nComp,1);
MeanDifference_pp   = zeros(nComp,1);
MedianDifference_pp = zeros(nComp,1);
CI95_Lower          = zeros(nComp,1);
CI95_Upper          = zeros(nComp,1);
Wilcoxon_p          = zeros(nComp,1);
SignedRank          = zeros(nComp,1);
Cohen_dz            = zeros(nComp,1);
RankBiserial_r      = zeros(nComp,1);
MSWins              = zeros(nComp,1);
BaselineWins        = zeros(nComp,1);
Ties                = zeros(nComp,1);

for c = 1:nComp

    b = baselineIdx(c);

    % Positive D = MS-LBiP better.
    D = 100*(Accuracy(:,4)-Accuracy(:,b));

    Comparison(c) = string(sprintf( ...
        '%s vs MS-LBiP',methodNames{b}));

    MeanDifference_pp(c)   = mean(D);
    MedianDifference_pp(c) = median(D);

    [Wilcoxon_p(c),~,stats] = ...
        signrank(Accuracy(:,4),Accuracy(:,b));

    SignedRank(c) = stats.signedrank;

    sdD = std(D);

    if sdD > 0
        Cohen_dz(c) = mean(D)/sdD;
    else
        Cohen_dz(c) = NaN;
    end

    % --------------------------------------------------------
    % Paired bootstrap 95% CI
    % --------------------------------------------------------
    rng(5000+c,'twister');

    nBoot = 10000;
    nR = numel(D);
    bootMean = zeros(nBoot,1);

    for bb = 1:nBoot
        idx = randi(nR,nR,1);
        bootMean(bb) = mean(D(idx));
    end

    CI = prctile(bootMean,[2.5 97.5]);

    CI95_Lower(c) = CI(1);
    CI95_Upper(c) = CI(2);

    % --------------------------------------------------------
    % Rank-biserial correlation
    % --------------------------------------------------------
    Dnz = D(D~=0);

    if isempty(Dnz)

        RankBiserial_r(c) = 0;

    else

        ranks = tiedrank(abs(Dnz));

        Wplus  = sum(ranks(Dnz>0));
        Wminus = sum(ranks(Dnz<0));

        RankBiserial_r(c) = ...
            (Wplus-Wminus)/(Wplus+Wminus);
    end

    MSWins(c)       = sum(D>0);
    BaselineWins(c) = sum(D<0);
    Ties(c)         = sum(D==0);
end

PairedAccuracy = table( ...
    Comparison, ...
    MeanDifference_pp, ...
    MedianDifference_pp, ...
    CI95_Lower, ...
    CI95_Upper, ...
    Wilcoxon_p, ...
    SignedRank, ...
    Cohen_dz, ...
    RankBiserial_r, ...
    MSWins, ...
    BaselineWins, ...
    Ties);

fprintf('\n=========== PAIRED ACCURACY COMPARISONS ===========\n');
disp(PairedAccuracy);

writetable(PairedAccuracy, ...
    'Final_Comparison_100Repeats_Paired_Accuracy.csv');

% ============================================================
% 7. MEAN CONFUSION MATRICES
% ============================================================

MeanConfusion = cell(numMethods,1);

for m = 1:numMethods

    Csum = zeros(numClasses);

    for r = 1:numRepeats
        Csum = Csum + Confusions{r,m};
    end

    MeanConfusion{m} = Csum/numRepeats;
end

% ============================================================
% 8. SAVE COMPLETE RESULTS
% ============================================================

save('Final_Comparison_100Repeats_Results.mat', ...
    'Summary','PairedAccuracy', ...
    'Accuracy','MacroPrecision','MacroRecall', ...
    'GMean','MacroF1', ...
    'Confusions','MeanConfusion','CVPartitions', ...
    'methodNames','numFolds','numRepeats','baseSeed','-v7.3');

fprintf('\n====================================================\n');
fprintf('FINISHED\n');
fprintf('====================================================\n');
fprintf('Saved:\n');
fprintf(' Final_Comparison_100Repeats_Results.mat\n');
fprintf(' Final_Comparison_100Repeats_Summary.csv\n');
fprintf(' Final_Comparison_100Repeats_Paired_Accuracy.csv\n');
fprintf('\nFeature cache:\n');
fprintf(' %s\n',FEATURE_FILE);


% ============================================================
% LOCAL FUNCTIONS
% ============================================================

function h = conventionalLBP(G)

    G = double(G);
    [R,C] = size(G);

    vals = zeros(max(R-2,0)*max(C-2,0),1);
    t = 0;

    offsets = [ ...
        -1 -1
        -1  0
        -1  1
         0  1
         1  1
         1  0
         1 -1
         0 -1];

    weights = 2.^(7:-1:0);

    for r = 2:R-1
        for c = 2:C-1

            center = G(r,c);
            code = 0;

            for k = 1:8

                bit = ...
                    G(r+offsets(k,1), ...
                      c+offsets(k,2)) > center;

                code = code + weights(k)*bit;
            end

            t = t+1;
            vals(t) = code;
        end
    end

    vals = vals(1:t);

    h = normalizeHist( ...
        histcounts(vals,-0.5:1:255.5));
end


function h = originalLBiP9(G)

    G = double(G);
    [R,C] = size(G);

    % Corrected original 9x9 LBiP weights.
    W = [ ...
        0 0 0 0  1 0 0 0 0
        0 0 0 1  2 1 0 0 0
        0 0 1 3  6 3 1 0 0
        0 1 4 10 20 10 4 1 0
        1 8 15 35 0 35 15 8 1
        0 1 4 10 20 10 4 1 0
        0 0 1 3  6 3 1 0 0
        0 0 0 1  2 1 0 0 0
        0 0 0 0  1 0 0 0 0];

    [dy,dx] = find(W>0);
    weights = W(W>0);

    dy = dy-5;
    dx = dx-5;

    vals = zeros(max(R-8,0)*max(C-8,0),1);
    t = 0;

    for r = 5:R-4
        for c = 5:C-4

            center = G(r,c);
            response = 0;

            for k = 1:numel(weights)

                bit = ...
                    G(r+dy(k),c+dx(k)) > center;

                response = ...
                    response + weights(k)*bit;
            end

            % Preserve 256-bin uint8 behavior.
            response = min(response,255);

            t = t+1;
            vals(t) = response;
        end
    end

    vals = vals(1:t);

    h = normalizeHist( ...
        histcounts(vals,-0.5:1:255.5));
end


function h = generalizedLBiP(G,radius)

    G = double(G);
    [R,C] = size(G);

    order = 2*radius;
    b = zeros(1,order+1);

    for k = 0:order
        b(k+1) = nchoosek(order,k);
    end

    offsets = [];
    rawW = [];

    for dy = -radius:radius
        for dx = -radius:radius

            if dy==0 && dx==0
                continue;
            end

            if abs(dy)+abs(dx)<=radius

                offsets(end+1,:) = [dy dx]; %#ok<AGROW>

                wy = b(dy+radius+1);
                wx = b(dx+radius+1);

                rawW(end+1,1) = wy*wx; %#ok<AGROW>
            end
        end
    end

    % Scale weights to 8-bit response range.
    scale = 255/sum(rawW);

    weights = max(1,round(rawW*scale));

    while sum(weights)>255

        [~,idx] = max(weights);

        if weights(idx)>1
            weights(idx)=weights(idx)-1;
        else
            break;
        end
    end

    vals = zeros( ...
        max(R-2*radius,0)* ...
        max(C-2*radius,0),1);

    t = 0;

    for r = 1+radius:R-radius
        for c = 1+radius:C-radius

            center = G(r,c);
            response = 0;

            for k = 1:size(offsets,1)

                bit = ...
                    G(r+offsets(k,1), ...
                      c+offsets(k,2)) > center;

                response = ...
                    response + weights(k)*bit;
            end

            response = min(response,255);

            t = t+1;
            vals(t) = response;
        end
    end

    vals = vals(1:t);

    h = normalizeHist( ...
        histcounts(vals,-0.5:1:255.5));
end


function h = normalizeHist(h)

    h = double(h(:)');

    % L1 normalization
    h = h/(sum(h)+eps);

    % Hellinger square-root transform
    h = sqrt(h);

    % L2 normalization
    h = h/(norm(h,2)+eps);
end


function [accuracy,macroPrecision,macroRecall,gmean,macroF1] = ...
    multiclassMetrics(C)

    C = double(C);

    TP = diag(C);
    FP = sum(C,1)'-TP;
    FN = sum(C,2)-TP;
    TN = sum(C(:))-TP-FP-FN;

    precision = TP./(TP+FP+eps);
    recall = TP./(TP+FN+eps);
    specificity = TN./(TN+FP+eps);

    classF1 = ...
        2.*precision.*recall./ ...
        (precision+recall+eps);

    classG = sqrt(recall.*specificity);

    accuracy = sum(TP)/sum(C(:));
    macroPrecision = mean(precision);
    macroRecall = mean(recall);
    macroF1 = mean(classF1);
    gmean = mean(classG);
end
