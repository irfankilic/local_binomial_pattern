%% ============================================================
% FINAL CONFUSION MATRIX ANALYSIS
% 100 Repeated Stratified 10-Fold Cross-Validation
%
% Methods:
% 1. Gray Histogram
% 2. LBP + Gray Histogram
% 3. Corrected LBiP + Gray Histogram
% 4. MS-LBiP + Gray Histogram
%
% OUTPUT FIGURES:
%
% Fig. 1-4:
%   Row-normalized (%) confusion matrices
%   based on mean of 100 repetitions.
%
% Fig. 5-8:
%   MATLAB confusionchart versions.
%   Mean matrices are converted to integer-valued matrices
%   while preserving the number of samples in each true class.
%
% IMPORTANT:
% - NO feature extraction
% - NO SVM retraining
% - NO new cross-validation
%% ============================================================

clear;
clc;
close all;


%% ============================================================
% 1. LOAD FINAL RESULTS
%% ============================================================

resultFile = 'Final_Comparison_100Repeats_Results.mat';

load(resultFile, ...
    'Confusions', ...
    'MeanConfusion', ...
    'methodNames', ...
    'Accuracy', ...
    'MacroPrecision', ...
    'MacroRecall', ...
    'GMean', ...
    'MacroF1', ...
    'numRepeats', ...
    'numFolds');

fprintf('\n============================================\n');
fprintf('FINAL CONFUSION MATRIX ANALYSIS\n');
fprintf('============================================\n');

fprintf('Number of repeats : %d\n',numRepeats);
fprintf('Number of folds   : %d\n',numFolds);


%% ============================================================
% 2. METHOD NAMES
%% ============================================================

paperNames = { ...
    'Gray Histogram', ...
    'LBP + Gray Histogram', ...
    'LBiP + Gray Histogram', ...
    'MS-LBiP + Gray Histogram'};

shortNames = { ...
    'Histogram', ...
    'LBP_Histogram', ...
    'LBiP_Histogram', ...
    'MS_LBiP_Histogram'};

numMethods = numel(paperNames);


%% ============================================================
% 3. INSPECT CONFUSION MATRICES
%% ============================================================

fprintf('\nConfusions size:\n');
disp(size(Confusions));

firstCM = Confusions{1,1};

numClasses = size(firstCM,1);

fprintf('Number of classes : %d\n',numClasses);

if numClasses ~= 17
    warning('Expected 17 classes, but %d were found.',numClasses);
end


%% ============================================================
% 4. CLASS LABELS
%% ============================================================

classLabels = [ ...
    "Watermelon"
    "Corn"
    "Pepper"
    "Aubergine"
    "Tomato"
    "Wild Herb"
    "Beans"
    "Cucumber"
    "Courgette"
    "Melon"
    "White Cabbage"
    "Black Cabbage"
    "Basil"
    "Parsley"
    "Carrot"
    "Mint"
    "Strawberry"
];

if numel(classLabels) ~= numClasses

    error(['Number of class labels (%d) does not match ' ...
           'confusion matrix size (%d).'], ...
           numel(classLabels),numClasses);

end


%% ============================================================
% 5. AUTOMATICALLY DETECT CONFUSIONS ORIENTATION
%
% Current result file:
% Confusions = 100 x 4
%
% Rows    = repetitions
% Columns = methods
%% ============================================================

confSize = size(Confusions);

fprintf('\nConfusions dimensions: %d x %d\n', ...
    confSize(1),confSize(2));

if confSize(1) == numRepeats && ...
        confSize(2) == numMethods

    fprintf('Detected format: Confusions{repeat,method}\n');

    getCM = @(rep,m) Confusions{rep,m};

elseif confSize(1) == numMethods && ...
        confSize(2) == numRepeats

    fprintf('Detected format: Confusions{method,repeat}\n');

    getCM = @(rep,m) Confusions{m,rep};

else

    error(['Unexpected Confusions dimensions: %d x %d. ' ...
           'Expected %d x %d or %d x %d.'], ...
           confSize(1),confSize(2), ...
           numRepeats,numMethods, ...
           numMethods,numRepeats);

end


%% ============================================================
% 6. CREATE FINAL MEAN CONFUSION MATRICES
%
% C_mean = (C1 + C2 + ... + C100) / 100
%
% Therefore:
%
% sum(C_mean(:)) = 6170
%
% CM_Sum:
% Only retained for internal checking.
%
% CM_Mean:
% Main confusion matrix representing the 6170-image dataset.
%
% CM_RowPercent:
% Row-normalized (%) matrix used in Figures 1-4.
%% ============================================================

CM_Sum        = cell(numMethods,1);
CM_Mean       = cell(numMethods,1);
CM_RowPercent = cell(numMethods,1);

for m = 1:numMethods

    CMsum = zeros(numClasses,numClasses);

    for rep = 1:numRepeats

        currentCM = getCM(rep,m);

        if ~isequal(size(currentCM), ...
                [numClasses numClasses])

            error(['Unexpected confusion matrix size at ' ...
                   'repeat %d, method %d.'], ...
                   rep,m);

        end

        CMsum = ...
            CMsum + double(currentCM);

    end


    %% Sum across repetitions
    CM_Sum{m} = CMsum;


    %% Mean confusion matrix
    CM = CMsum / numRepeats;

    CM_Mean{m} = CM;


    %% --------------------------------------------------------
    % Row-normalized confusion matrix (%)
    %% --------------------------------------------------------

    rowTotals = sum(CM,2);

    CMpct = zeros(size(CM));

    for r = 1:numClasses

        if rowTotals(r) > 0

            CMpct(r,:) = ...
                100 * CM(r,:) / rowTotals(r);

        end

    end

    CM_RowPercent{m} = CMpct;

end


%% ============================================================
% 7. CHECK SAMPLE COUNTS
%
% Each mean confusion matrix should represent 6170 samples.
%% ============================================================

fprintf('\n============================================\n');
fprintf('FINAL MEAN CONFUSION MATRIX CHECK\n');
fprintf('============================================\n');

finalSampleCounts = zeros(numMethods,1);

for m = 1:numMethods

    finalSampleCounts(m) = ...
        sum(CM_Mean{m}(:));

    fprintf('%-30s : %.2f samples\n', ...
        paperNames{m}, ...
        finalSampleCounts(m));

end

fprintf('\nExpected dataset size: 6170 samples\n');

if all(abs(finalSampleCounts - 6170) < 1e-6)

    fprintf(['CHECK PASSED: All mean confusion matrices ' ...
             'represent 6170 samples.\n']);

else

    warning(['At least one mean confusion matrix does not ' ...
             'sum to 6170.']);

end


%% ============================================================
% 8. CREATE INTEGER CONFUSION MATRICES
%
% Required only for MATLAB confusionchart (Figures 5-8).
%
% IMPORTANT:
%
% Direct rounding:
%
%     round(CM_Mean)
%
% may change the total number of samples.
%
% Instead, the following procedure preserves the number of
% samples in EACH TRUE CLASS:
%
% 1. Floor all cells in each row.
% 2. Calculate remaining samples.
% 3. Assign them to cells with largest fractional parts.
%
% This is a largest-remainder allocation.
%
% Result:
% - all cells are integers
% - row totals are preserved
% - total = 6170
%% ============================================================

CM_Integer = cell(numMethods,1);

for m = 1:numMethods

    CM = CM_Mean{m};

    CMint = zeros(size(CM));

    for r = 1:numClasses

        rowValues = CM(r,:);

        %% Target number of samples in this true class
        targetRowTotal = round(sum(rowValues));

        %% Integer base
        baseValues = floor(rowValues);

        %% Fractional components
        fractionalParts = ...
            rowValues - baseValues;

        %% Remaining samples
        remaining = ...
            targetRowTotal - sum(baseValues);

        %% Start with floor values
        integerRow = baseValues;

        %% Assign remaining samples to largest fractions
        if remaining > 0

            [~,order] = ...
                sort(fractionalParts,'descend');

            integerRow( ...
                order(1:remaining)) = ...
                integerRow(order(1:remaining)) + 1;

        end

        CMint(r,:) = integerRow;

    end

    CM_Integer{m} = CMint;

end


%% ============================================================
% 9. CHECK INTEGER CONFUSION MATRICES
%% ============================================================

fprintf('\n============================================\n');
fprintf('INTEGER CONFUSION MATRIX CHECK\n');
fprintf('============================================\n');

for m = 1:numMethods

    totalInteger = ...
        sum(CM_Integer{m}(:));

    fprintf('%-30s : %d samples\n', ...
        paperNames{m}, ...
        totalInteger);

end


%% ============================================================
% 10. DISPLAY FINAL PERFORMANCE VALUES
%% ============================================================

fprintf('\n============================================\n');
fprintf('FINAL PERFORMANCE\n');
fprintf('============================================\n');


%% Automatically detect metric orientation

if size(Accuracy,1) == numMethods

    metricValue = @(X,m) X(m,:);

elseif size(Accuracy,2) == numMethods

    metricValue = @(X,m) X(:,m);

else

    error('Unexpected metric matrix dimensions.');

end


for m = 1:numMethods

    accValues = metricValue(Accuracy,m);
    preValues = metricValue(MacroPrecision,m);
    recValues = metricValue(MacroRecall,m);
    gmValues  = metricValue(GMean,m);
    f1Values  = metricValue(MacroF1,m);

    fprintf('\n%s\n',paperNames{m});

    fprintf('Accuracy  : %.3f +/- %.3f %%\n', ...
        mean(accValues)*100, ...
        std(accValues)*100);

    fprintf('Precision : %.3f +/- %.3f %%\n', ...
        mean(preValues)*100, ...
        std(preValues)*100);

    fprintf('Recall    : %.3f +/- %.3f %%\n', ...
        mean(recValues)*100, ...
        std(recValues)*100);

    fprintf('GMean     : %.3f +/- %.3f %%\n', ...
        mean(gmValues)*100, ...
        std(gmValues)*100);

    fprintf('Macro-F1  : %.3f +/- %.3f %%\n', ...
        mean(f1Values)*100, ...
        std(f1Values)*100);

end


%% ============================================================
% 11. SAVE CONFUSION MATRICES AS CSV
%% ============================================================

variableNames = ...
    matlab.lang.makeValidName(cellstr(classLabels));


for m = 1:numMethods

    %% --------------------------------------------------------
    % A. Mean confusion matrix
    %% --------------------------------------------------------

    Tmean = array2table( ...
        CM_Mean{m}, ...
        'VariableNames',variableNames);

    Tmean = addvars( ...
        Tmean, ...
        classLabels, ...
        'Before',1, ...
        'NewVariableNames','TrueClass');

    filename = ...
        ['CM_' shortNames{m} ...
         '_Mean_6170Samples.csv'];

    writetable(Tmean,filename);


    %% --------------------------------------------------------
    % B. Row-normalized (%)
    %% --------------------------------------------------------

    Tpercent = array2table( ...
        CM_RowPercent{m}, ...
        'VariableNames',variableNames);

    Tpercent = addvars( ...
        Tpercent, ...
        classLabels, ...
        'Before',1, ...
        'NewVariableNames','TrueClass');

    filename = ...
        ['CM_' shortNames{m} ...
         '_RowNormalized_Percent.csv'];

    writetable(Tpercent,filename);


    %% --------------------------------------------------------
    % C. Integer matrix used by confusionchart
    %% --------------------------------------------------------

    Tinteger = array2table( ...
        CM_Integer{m}, ...
        'VariableNames',variableNames);

    Tinteger = addvars( ...
        Tinteger, ...
        classLabels, ...
        'Before',1, ...
        'NewVariableNames','TrueClass');

    filename = ...
        ['CM_' shortNames{m} ...
         '_Integer_6170Samples.csv'];

    writetable(Tinteger,filename);

end


%% ============================================================
% 12. FIGURES 1-4
%
% PAPER-QUALITY ROW-NORMALIZED CONFUSION MATRICES
%
% Soft grayscale:
% White -> light gray -> dark gray
%% ============================================================

nColors = 256;

grayStart = 1.00;
grayEnd   = 0.25;

grayValues = ...
    linspace(grayStart,grayEnd,nColors)';

customMap = [ ...
    grayValues ...
    grayValues ...
    grayValues];


for m = 1:numMethods

    CMpct = CM_RowPercent{m};

    fig = figure( ...
        'Color','w', ...
        'Units','pixels', ...
        'Position',[50 50 2600 2200]);

    ax = axes(fig);
    ax.Units = 'normalized';
    ax.Position = [0.17 0.20 0.68 0.72];

    imagesc(ax,CMpct);

    axis(ax,'square');

    colormap(ax,customMap);

    clim(ax,[0 100]);


    %% --------------------------------------------------------
    % Colorbar
    %% --------------------------------------------------------

    cb = colorbar(ax);

    cb.Label.String = 'Percentage (%)';
    cb.FontSize = 23;
    cb.FontWeight = 'bold';
    cb.Label.FontSize = 26;
    cb.Label.FontWeight = 'bold';

    cb.Ticks = 0:20:100;


    %% --------------------------------------------------------
    % Axis labels
    %% --------------------------------------------------------

    xlabel(ax, ...
        'Predicted Class', ...
        'FontSize',28, ...
        'FontWeight','bold');

    ylabel(ax, ...
        'True Class', ...
        'FontSize',28, ...
        'FontWeight','bold');


    %% --------------------------------------------------------
    % Title
    %% --------------------------------------------------------

    title(ax, ...
        paperNames{m}, ...
        'FontSize',32, ...
        'FontWeight','bold');


    %% --------------------------------------------------------
    % Class labels
    %% --------------------------------------------------------

    xticks(ax,1:numClasses);
    yticks(ax,1:numClasses);

    xticklabels(ax,classLabels);
    yticklabels(ax,classLabels);

    xtickangle(ax,45);

    set(ax, ...
        'FontSize',23, ...
        'FontWeight','bold', ...
        'TickLength',[0 0], ...
        'Box','on', ...
        'Layer','top');


    %% --------------------------------------------------------
    % Grid
    %% --------------------------------------------------------

    hold(ax,'on');

    for k = 0.5:1:(numClasses+0.5)

        xline(ax,k, ...
            'Color',[0.85 0.85 0.85], ...
            'LineWidth',0.35);

        yline(ax,k, ...
            'Color',[0.85 0.85 0.85], ...
            'LineWidth',0.35);

    end


    %% --------------------------------------------------------
    % Cell values
    %
    % Diagonal:
    % always shown
    %
    % Off-diagonal:
    % shown when >= 0.5%
    %% --------------------------------------------------------

    for i = 1:numClasses

        for j = 1:numClasses

            value = CMpct(i,j);

            if (i == j) || (value >= 0.5)

                %% Text color

                if value >= 55

                    textColor = [1 1 1];

                else

                    textColor = [0.10 0.10 0.10];

                end


                %% Font

                if i == j

                    fontWeight = 'bold';
                    fontSize   = 23;

                else

                    fontWeight = 'bold';
                    fontSize   = 22;

                end


                %% Value

                text(ax,j,i, ...
                    sprintf('%.1f',value), ...
                    'HorizontalAlignment','center', ...
                    'VerticalAlignment','middle', ...
                    'FontSize',fontSize, ...
                    'FontWeight',fontWeight, ...
                    'Color',textColor);

            end

        end

    end

    hold(ax,'off');
    drawnow;


    %% --------------------------------------------------------
    % Save Figure 1-4 as PNG
    %% --------------------------------------------------------

    pngName = ...
        ['CM_' shortNames{m} ...
         '_RowNormalized.png'];

    set(fig,'PaperPositionMode','auto');
    drawnow;
    print(fig,pngName,'-dpng','-r300');


    %% --------------------------------------------------------
    % Save vector PDF
    %% --------------------------------------------------------

    pdfName = ...
        ['CM_' shortNames{m} ...
         '_RowNormalized.pdf'];

    drawnow;
    print(fig,pdfName,'-dpdf','-painters','-bestfit');

end


%% ============================================================
% 13. FIGURES 5-8
%
% MATLAB CONFUSIONCHART
%
% IMPORTANT:
% confusionchart requires integer-valued confusion matrices.
%
% Therefore:
% CM_Integer is used instead of CM_Mean.
%
% CM_Integer:
% - represents 6170 samples
% - preserves each true-class sample count
% - is derived from the 100-repeat mean matrix
%% ============================================================

for m = 1:numMethods

    fig = figure( ...
        'Color','w', ...
        'Units','pixels', ...
        'Position',[50 50 2600 2200]);

    %% --------------------------------------------------------
    % IMPORTANT FIX:
    %
    % DO NOT use:
    % confusionchart(CM_Mean{m},...)
    %
    % because CM_Mean contains decimals.
    %
    % Use integer-preserving matrix instead.
    %% --------------------------------------------------------

    cmChart = confusionchart( ...
        CM_Integer{m}, ...
        cellstr(classLabels));


    %% --------------------------------------------------------
    % Title
    %% --------------------------------------------------------

    cmChart.Title = ...
        [paperNames{m} ' - Confusion Matrix'];


    %% --------------------------------------------------------
    % Summaries
    %% --------------------------------------------------------

    cmChart.RowSummary = ...
        'row-normalized';

    cmChart.ColumnSummary = ...
        'column-normalized';


    %% --------------------------------------------------------
    % Font
    %% --------------------------------------------------------

    cmChart.FontSize = 23;
    % FontWeight availability depends on MATLAB version.
    if isprop(cmChart,'FontWeight')
        cmChart.FontWeight = 'bold';
    else
        drawnow;
        fontObjects = findall(fig,'-property','FontWeight');
        for h = reshape(fontObjects,1,[])
            try
                set(h,'FontWeight','bold');
            catch
                % Some internal chart objects may be read-only.
            end
        end
    end


    %% --------------------------------------------------------
    % Colormap
    %
    % Use a softer grayscale instead of MATLAB default.
    %% --------------------------------------------------------

    colormap(fig,customMap);
    drawnow;


    %% --------------------------------------------------------
    % Save PNG
    %% --------------------------------------------------------

    filename = ...
        ['CM_' shortNames{m} ...
         '_ConfusionChart.png'];

    set(fig,'PaperPositionMode','auto');
    drawnow;
    print(fig,filename,'-dpng','-r300');


    %% --------------------------------------------------------
    % Save PDF
    %% --------------------------------------------------------

    pdfName = ...
        ['CM_' shortNames{m} ...
         '_ConfusionChart.pdf'];

    drawnow;
    print(fig,pdfName,'-dpdf','-painters','-bestfit');

end


%% ============================================================
% 14. CLASS-WISE RECALL / SENSITIVITY
%
% Based on mean row-normalized confusion matrix,
% NOT the rounded integer matrix.
%% ============================================================

fprintf('\n============================================\n');
fprintf('CLASS-WISE RECALL / SENSITIVITY\n');
fprintf('============================================\n');

ClassRecall = zeros(numClasses,numMethods);


for m = 1:numMethods

    fprintf('\n%s\n',paperNames{m});
    fprintf('--------------------------------------------\n');

    diagonalValues = ...
        diag(CM_RowPercent{m});

    ClassRecall(:,m) = ...
        diagonalValues;


    for c = 1:numClasses

        fprintf('%-20s : %6.2f %%\n', ...
            char(classLabels(c)), ...
            diagonalValues(c));

    end

end


%% ============================================================
% 15. SAVE CLASS-WISE RECALL
%% ============================================================

ClassRecallTable = table( ...
    classLabels, ...
    ClassRecall(:,1), ...
    ClassRecall(:,2), ...
    ClassRecall(:,3), ...
    ClassRecall(:,4), ...
    'VariableNames',{ ...
        'Class', ...
        'Histogram', ...
        'LBP_Histogram', ...
        'LBiP_Histogram', ...
        'MS_LBiP_Histogram'});

writetable( ...
    ClassRecallTable, ...
    'Class_Wise_Recall_All_Methods.csv');


%% ============================================================
% 16. ACCURACY FROM MEAN CONFUSION MATRIX
%% ============================================================

fprintf('\n============================================\n');
fprintf('MEAN CONFUSION MATRIX ACCURACY\n');
fprintf('============================================\n');

CM_Accuracy = zeros(numMethods,1);


for m = 1:numMethods

    CM_Accuracy(m) = ...
        100 * trace(CM_Mean{m}) / ...
        sum(CM_Mean{m}(:));

    fprintf('%-30s : %.4f %%\n', ...
        paperNames{m}, ...
        CM_Accuracy(m));

end


%% ============================================================
% 17. ACCURACY FROM INTEGER CONFUSION MATRIX
%
% Only to verify that conversion for Figures 5-8
% did not materially alter accuracy.
%% ============================================================

fprintf('\n============================================\n');
fprintf('INTEGER MATRIX ACCURACY CHECK\n');
fprintf('============================================\n');

CM_IntegerAccuracy = zeros(numMethods,1);


for m = 1:numMethods

    CM_IntegerAccuracy(m) = ...
        100 * trace(CM_Integer{m}) / ...
        sum(CM_Integer{m}(:));

    fprintf('%-30s : %.4f %%\n', ...
        paperNames{m}, ...
        CM_IntegerAccuracy(m));

end


%% ============================================================
% 18. REPORTED ACCURACY CONSISTENCY CHECK
%% ============================================================

fprintf('\n============================================\n');
fprintf('ACCURACY CONSISTENCY CHECK\n');
fprintf('============================================\n');

ReportedMeanAccuracy = zeros(numMethods,1);


for m = 1:numMethods

    accValues = metricValue(Accuracy,m);

    ReportedMeanAccuracy(m) = ...
        mean(accValues)*100;


    fprintf('\n%s\n',paperNames{m});

    fprintf('Reported mean accuracy : %.4f %%\n', ...
        ReportedMeanAccuracy(m));

    fprintf('Mean CM accuracy       : %.4f %%\n', ...
        CM_Accuracy(m));

    fprintf('Integer CM accuracy    : %.4f %%\n', ...
        CM_IntegerAccuracy(m));

    fprintf('Mean CM difference     : %.6f pp\n', ...
        CM_Accuracy(m) - ...
        ReportedMeanAccuracy(m));

    fprintf('Integer CM difference  : %.6f pp\n', ...
        CM_IntegerAccuracy(m) - ...
        ReportedMeanAccuracy(m));

end


%% ============================================================
% 19. SAVE SUMMARY TABLE
%% ============================================================

SummaryTable = table( ...
    string(paperNames(:)), ...
    finalSampleCounts, ...
    ReportedMeanAccuracy, ...
    CM_Accuracy, ...
    CM_IntegerAccuracy, ...
    CM_Accuracy - ReportedMeanAccuracy, ...
    CM_IntegerAccuracy - ReportedMeanAccuracy, ...
    'VariableNames',{ ...
        'Method', ...
        'SamplesRepresented', ...
        'ReportedMeanAccuracy_Percent', ...
        'MeanConfusionMatrixAccuracy_Percent', ...
        'IntegerConfusionMatrixAccuracy_Percent', ...
        'MeanCM_Difference_pp', ...
        'IntegerCM_Difference_pp'});

writetable( ...
    SummaryTable, ...
    'Confusion_Matrix_Summary.csv');


%% ============================================================
% 20. SAVE EVERYTHING
%% ============================================================

save( ...
    'Final_100Repeat_Mean_Confusion_Matrices.mat', ...
    'CM_Sum', ...
    'CM_Mean', ...
    'CM_Integer', ...
    'CM_RowPercent', ...
    'ClassRecall', ...
    'CM_Accuracy', ...
    'CM_IntegerAccuracy', ...
    'ReportedMeanAccuracy', ...
    'finalSampleCounts', ...
    'paperNames', ...
    'shortNames', ...
    'classLabels', ...
    'numRepeats', ...
    'numFolds', ...
    '-v7.3');


%% ============================================================
% 21. FINISHED
%% ============================================================

fprintf('\n============================================\n');
fprintf('CONFUSION MATRIX ANALYSIS COMPLETED\n');
fprintf('============================================\n');

fprintf('\nNo model was retrained.\n');
fprintf('No new cross-validation was performed.\n');

fprintf('\n--------------------------------------------\n');
fprintf('FIGURES 1-4\n');
fprintf('--------------------------------------------\n');

fprintf('Row-normalized mean confusion matrices\n');
fprintf('Soft grayscale colormap\n');
fprintf('Based directly on 100-repeat mean results\n');


fprintf('\n--------------------------------------------\n');
fprintf('FIGURES 5-8\n');
fprintf('--------------------------------------------\n');

fprintf('MATLAB confusionchart figures\n');
fprintf('Integer-valued matrices\n');
fprintf('6170 total samples preserved\n');
fprintf('True-class row totals preserved\n');


fprintf('\nGenerated files:\n');

for m = 1:numMethods

    fprintf('\n%s\n',paperNames{m});

    fprintf('  Fig A: CM_%s_RowNormalized.png\n', ...
        shortNames{m});

    fprintf('  Fig B: CM_%s_ConfusionChart.png\n', ...
        shortNames{m});

end


fprintf('\nAdditional outputs:\n');

fprintf(' - Mean confusion matrix CSV files\n');
fprintf(' - Integer confusion matrix CSV files\n');
fprintf(' - Row-normalized percentage CSV files\n');
fprintf(' - Vector PDF files\n');
fprintf(' - Class_Wise_Recall_All_Methods.csv\n');
fprintf(' - Confusion_Matrix_Summary.csv\n');
fprintf(' - Final_100Repeat_Mean_Confusion_Matrices.mat\n');

fprintf('\nDONE.\n');