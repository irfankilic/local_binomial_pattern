
%% Nadeau-Bengio Corrected Repeated CV Test
% MATLAB R2022a
% 100 repetitions x 10-fold cross-validation
% Identical saved CV partitions
% Fold-level checkpoint and resume support

clear;
clc;
close all;

%% 1. CONFIGURATION

FEATURE_FILE = 'Final_Comparison_Features.mat';

RESULT_FILE = ...
    'Final_Comparison_100Repeats_Results.mat';

CHECKPOINT_FILE = ...
    'Corrected_CV_Checkpoint.mat';

OUTPUT_FILE = ...
    'Corrected_CV_Statistical_Results.mat';

CSV_FILE = ...
    'Corrected_CV_Statistical_Results.csv';

numRepeats = 100;
numFolds = 10;
numClasses = 17;

baseSeed = 2026;
alpha = 0.05;

maxNumCompThreads(8);

%% 2. LOAD EXISTING FEATURES AND PARTITIONS

assert(isfile(FEATURE_FILE), ...
    'Feature file not found.');

assert(isfile(RESULT_FILE), ...
    'Original result file not found.');

F = load(FEATURE_FILE, ...
    'GrayHist','LBPHist','OrigLBiP', ...
    'MS3','MS5','MS7','MS9','Y');

S = load(RESULT_FILE, ...
    'CVPartitions','Accuracy');

Y = double(F.Y(:));

CVPartitions = S.CVPartitions;

assert(numel(CVPartitions) >= numRepeats, ...
    'Insufficient saved CV partitions.');

assert(all(ismember(Y,1:numClasses)), ...
    'Invalid class labels.');

%% 3. FEATURE CONFIGURATIONS

X = cell(4,1);

% M1: Histogram
X{1} = F.GrayHist;

% M2: Conventional LBP + Histogram
X{2} = [F.GrayHist F.LBPHist];

% M3: Original LBiP + Histogram
X{3} = [F.GrayHist F.OrigLBiP];

% M4: Proposed MS-LBiP
X{4} = [F.GrayHist ...
        F.MS3 F.MS5 F.MS7 F.MS9];

methodNames = {
    'Histogram'
    'LBP + Histogram'
    'Original LBiP + Histogram'
    'MS-LBiP'
};

numMethods = numel(methodNames);

for m = 1:numMethods
    assert(size(X{m},1)==numel(Y), ...
        'Feature and label count mismatch.');
end

%% 4. INITIALIZE FOLD-LEVEL RESULTS

FoldAccuracy = nan( ...
    numRepeats,numFolds,numMethods);

TrainSize = nan(numRepeats,numFolds);
TestSize  = nan(numRepeats,numFolds);

%% Resume interrupted experiment

if isfile(CHECKPOINT_FILE)

    C = load(CHECKPOINT_FILE);

    assert(isequal(size(C.FoldAccuracy), ...
        size(FoldAccuracy)), ...
        'Checkpoint dimensions do not match.');

    assert(isequal(C.methodNames,methodNames), ...
        'Checkpoint methods do not match.');

    FoldAccuracy = C.FoldAccuracy;
    TrainSize = C.TrainSize;
    TestSize = C.TestSize;

    fprintf('Checkpoint loaded.\n');

end

%% 5. CUBIC SVM CONFIGURATION

svmTemplate = templateSVM( ...
    'KernelFunction','polynomial', ...
    'PolynomialOrder',3, ...
    'KernelScale','auto', ...
    'BoxConstraint',1, ...
    'Standardize',true);

%% 6. REPEATED CROSS-VALIDATION

fprintf('\nStarting repeated CV...\n');

totalTimer = tic;

for r = 1:numRepeats

    cv = CVPartitions{r};

    assert(cv.NumObservations==numel(Y), ...
        'Partition/sample count mismatch.');

    assert(cv.NumTestSets==numFolds, ...
        'Fold count mismatch.');

    fprintf('\nREPEAT %d/%d\n', ...
        r,numRepeats);

    for k = 1:numFolds

        tr = training(cv,k);
        te = test(cv,k);

        TrainSize(r,k) = sum(tr);
        TestSize(r,k) = sum(te);

        for m = 1:numMethods

            % Skip previously completed models
            if ~isnan(FoldAccuracy(r,k,m))
                continue;
            end

            % Reproducible seed for each model
            rng(baseSeed + ...
                (r-1)*numFolds + k-1, ...
                'twister');

            model = fitcecoc( ...
                X{m}(tr,:),Y(tr), ...
                'Learners',svmTemplate, ...
                'Coding','onevsone', ...
                'ClassNames',(1:numClasses)');

            YPred = predict(model,X{m}(te,:));

            % Accuracy in percentage units
            FoldAccuracy(r,k,m) = ...
                100*mean(YPred==Y(te));

            fprintf( ...
                'Fold %02d | %-28s | %.4f%%\n', ...
                k,methodNames{m}, ...
                FoldAccuracy(r,k,m));

            % Save after each completed model
            save(CHECKPOINT_FILE, ...
                'FoldAccuracy', ...
                'TrainSize','TestSize', ...
                'methodNames');

            clear model YPred;

        end

    end

end

fprintf('\nTotal elapsed time: %.2f hours\n', ...
    toc(totalTimer)/3600);

assert(all(isfinite(FoldAccuracy(:))), ...
    'Incomplete cross-validation results.');

%% 7. NADEAU-BENGIO CORRECTED T-TEST

% MS-LBiP is method 4.
% Compare MS-LBiP against methods 1, 2 and 3.

targetMethod = 4;
baselineMethods = [1 2 3];

numComparisons = numel(baselineMethods);

N = numRepeats*numFolds;
df = N-1;

% Average test-to-training sample ratio
testTrainRatio = mean( ...
    TestSize(:)./TrainSize(:));

% Nadeau-Bengio correction factor
correctionFactor = 1/N + testTrainRatio;

criticalT = tinv(1-alpha/2,df);

%% Allocate statistical results

Comparison = strings(numComparisons,1);

BaselineAccuracy = zeros(numComparisons,1);
MSLBiPAccuracy = zeros(numComparisons,1);

MeanDifference_pp = zeros(numComparisons,1);
StdDifference_pp = zeros(numComparisons,1);

CorrectedSE = zeros(numComparisons,1);
Corrected_t = zeros(numComparisons,1);

Corrected_p = zeros(numComparisons,1);

CI95_Lower_pp = zeros(numComparisons,1);
CI95_Upper_pp = zeros(numComparisons,1);

Significant = false(numComparisons,1);

MSWins = zeros(numComparisons,1);
BaselineWins = zeros(numComparisons,1);
Ties = zeros(numComparisons,1);

%% Perform paired comparisons

for c = 1:numComparisons

    b = baselineMethods(c);

    A = FoldAccuracy(:,:,targetMethod);
    B = FoldAccuracy(:,:,b);

    % Paired differences in percentage points
    D = A(:)-B(:);

    Comparison(c) = ...
        "MS-LBiP vs " + string(methodNames{b});

    BaselineAccuracy(c) = mean(B(:));
    MSLBiPAccuracy(c) = mean(A(:));

    % Mean and standard deviation
    MeanDifference_pp(c) = mean(D);
    StdDifference_pp(c) = std(D,0);

    % Corrected standard error
    CorrectedSE(c) = sqrt( ...
        correctionFactor*var(D,0));

    % Corrected t-statistic and p-value
    if CorrectedSE(c)>0

        Corrected_t(c) = ...
            MeanDifference_pp(c)/CorrectedSE(c);

        Corrected_p(c) = ...
            2*tcdf(-abs(Corrected_t(c)),df);

    elseif MeanDifference_pp(c)==0

        Corrected_t(c) = 0;
        Corrected_p(c) = 1;

    else

        % Degenerate variance: inference undefined
        Corrected_t(c) = NaN;
        Corrected_p(c) = NaN;

    end

    % Corrected 95% confidence interval
    CI95_Lower_pp(c) = ...
        MeanDifference_pp(c) ...
        - criticalT*CorrectedSE(c);

    CI95_Upper_pp(c) = ...
        MeanDifference_pp(c) ...
        + criticalT*CorrectedSE(c);

    if CorrectedSE(c)==0
        CI95_Lower_pp(c) = NaN;
        CI95_Upper_pp(c) = NaN;
    end

    Significant(c) = Corrected_p(c)<alpha;

    % Descriptive paired fold counts
    MSWins(c) = sum(D>0);
    BaselineWins(c) = sum(D<0);
    Ties(c) = sum(D==0);

end

%% 8. HOLM MULTIPLE COMPARISON CORRECTION

Holm_p = nan(numComparisons,1);

valid = find(isfinite(Corrected_p));

[sortedP,order] = sort(Corrected_p(valid));

adjustedP = zeros(size(sortedP));

for i = 1:numel(sortedP)

    adjustedP(i) = min(1, ...
        (numComparisons-i+1)*sortedP(i));

end

adjustedP = cummax(adjustedP);

Holm_p(valid(order)) = adjustedP;

HolmSignificant = Holm_p<alpha;

%% 9. CREATE FINAL STATISTICAL TABLE

StatisticalResults = table( ...
    Comparison, ...
    BaselineAccuracy, ...
    MSLBiPAccuracy, ...
    MeanDifference_pp, ...
    StdDifference_pp, ...
    CorrectedSE, ...
    Corrected_t, ...
    Corrected_p, ...
    Holm_p, ...
    CI95_Lower_pp, ...
    CI95_Upper_pp, ...
    Significant, ...
    HolmSignificant, ...
    MSWins, ...
    BaselineWins, ...
    Ties);

fprintf('\n====================================\n');
fprintf('CORRECTED REPEATED CV T-TEST\n');
fprintf('====================================\n');

fprintf('Number of paired folds: %d\n',N);
fprintf('Degrees of freedom: %d\n',df);
fprintf('Test/train ratio: %.8f\n',testTrainRatio);
fprintf('Correction factor: %.8f\n',correctionFactor);

disp(StatisticalResults);

%% 10. ORIGINAL LBiP VS MS-LBiP

fprintf('\nPRIMARY COMPARISON\n');
fprintf('MS-LBiP vs Original LBiP\n');

disp(StatisticalResults(3,:));

%% 11. COMPARE WITH PREVIOUS ACCURACY RESULTS

% Calculate repeat-level accuracy using fold sizes.

RepeatAccuracy = zeros(numRepeats,numMethods);

for r = 1:numRepeats

    for m = 1:numMethods

        a = reshape( ...
            FoldAccuracy(r,:,m),1,[]);

        w = TestSize(r,:);

        RepeatAccuracy(r,m) = ...
            sum(a.*w)/sum(w);

    end

end

NewMeanAccuracy = mean(RepeatAccuracy,1)';

if isfield(S,'Accuracy') && ...
        size(S.Accuracy,2)==numMethods && ...
        size(S.Accuracy,1)==numRepeats

    PreviousMeanAccuracy = mean(S.Accuracy,1)';

    % Convert fractions to percentages if needed
    if max(PreviousMeanAccuracy)<=1
        PreviousMeanAccuracy = ...
            100*PreviousMeanAccuracy;
    end

    Difference_pp = ...
        NewMeanAccuracy-PreviousMeanAccuracy;

    ReproducibilityCheck = table( ...
        methodNames, ...
        PreviousMeanAccuracy, ...
        NewMeanAccuracy, ...
        Difference_pp);

    fprintf('\nREPRODUCIBILITY CHECK\n');

    disp(ReproducibilityCheck);

    writetable(ReproducibilityCheck, ...
        'Corrected_CV_Reproducibility_Check.csv');

end

%% 12. SAVE RESULTS

writetable(StatisticalResults,CSV_FILE);

save(OUTPUT_FILE, ...
    'StatisticalResults', ...
    'FoldAccuracy', ...
    'RepeatAccuracy', ...
    'TrainSize','TestSize', ...
    'testTrainRatio', ...
    'correctionFactor', ...
    'numRepeats','numFolds', ...
    'df','alpha','methodNames');

%% 13. CONFIDENCE INTERVAL PLOT

figure('Color','w');

x = 1:numComparisons;

lowerError = ...
    MeanDifference_pp-CI95_Lower_pp;

upperError = ...
    CI95_Upper_pp-MeanDifference_pp;

errorbar(x,MeanDifference_pp, ...
    lowerError,upperError, ...
    'o','LineWidth',1.8, ...
    'MarkerSize',7);

hold on;

yline(0,'--k','LineWidth',1.2);

xticks(x);

xticklabels({
    'Histogram'
    'LBP + Histogram'
    'Original LBiP + Histogram'
});

xtickangle(15);

ylabel('Accuracy improvement (percentage points)');

title('MS-LBiP: Corrected 95% Confidence Intervals');

grid on;
box on;

exportgraphics(gcf, ...
    'Corrected_CV_Confidence_Intervals.png', ...
    'Resolution',300);

fprintf('\nAnalysis completed successfully.\n');
fprintf('Results saved to:\n%s\n%s\n', ...
    OUTPUT_FILE,CSV_FILE);
