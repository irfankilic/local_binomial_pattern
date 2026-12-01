%% MS-LBiP: three-version paired benchmark | MATLAB R2022a
% No training or SVM prediction. Run with other workloads stopped.
function MSLBiP_ThreeVersions_FairBenchmark_R2022a
clc; profile off;
FEATURE_FILE = 'Final_Comparison_Features.mat';
RESULT_FILE = 'Final_Comparison_100Repeats_Results.mat';
DATASET_DIR = 'data';
N_IMAGES = 100; N_REPEATS = 6; SEED = 2026;
REPEAT_ID = 1; FOLD_ID = 1; CPU_THREADS = 8;
PREFIX = 'MSLBiP_ThreeVersions_FairBenchmark';
previousThreads = maxNumCompThreads(CPU_THREADS);
restoreThreads = onCleanup(@() maxNumCompThreads(previousThreads));
S = load(FEATURE_FILE,'GrayHist','MS3','MS5','MS7','MS9','Y','imagePaths');
R = load(RESULT_FILE,'CVPartitions');
Xref = [S.GrayHist S.MS3 S.MS5 S.MS7 S.MS9];
assert(size(Xref,2)==1280 && size(Xref,1)==numel(S.Y));
assert(numel(S.imagePaths)==numel(S.Y),'Cached imagePaths required');
paths = cellstr(string(S.imagePaths(:)));
testIdx = find(test(R.CVPartitions{REPEAT_ID},FOLD_ID));
assert(numel(testIdx)>=N_IMAGES,'Not enough test images');
rng(SEED,'twister'); idx = testIdx(randperm(numel(testIdx),N_IMAGES));
n = numel(idx); images = cell(n,1); readMs = zeros(n,1);
rows = zeros(n,1); cols = rows;
for j=1:n
    i=idx(j); path=paths{i};
    if ~isfile(path)
        [~,stem,ext]=fileparts(path);
        path=fullfile(DATASET_DIR,num2str(S.Y(i)),[stem ext]);
    end
    assert(isfile(path),'Missing image: %s',path);
    t=tic; images{j}=imread(path); readMs(j)=1000*toc(t);
    rows(j)=size(images{j},1); cols(j)=size(images{j},2);
end
names = ["V1_Original"; "V2_VectorizedDouble"; "V3_OptimizedInteger"];
% Warm-up and exact verification outside timing.
err=zeros(n,3);
for j=1:n
    for v=1:3
        x=extract1280(images{j},v);
        err(j,v)=max(abs(x-Xref(idx(j),:)));
        assert(isequal(x,Xref(idx(j),:)), ...
            'Feature mismatch: image %d, version %d, max error %.17g',idx(j),v,err(j,v));
    end
end
fprintf('All %d images match the cache exactly for all versions.\n',n);
% Each image sees all six method orders across six repetitions.
orders=perms(1:3);
T=zeros(n,3,N_REPEATS); scales=zeros(n,4,3,N_REPEATS);
for rep=1:N_REPEATS
    fprintf('Repeat %d/%d\n',rep,N_REPEATS);
    for j=randperm(n)
        order=orders(mod(rep+j-2,6)+1,:);
        for v=order
            t=tic; x=extract1280(images{j},v); T(j,v,rep)=1000*toc(t);
        end
    end
end
for rep=1:N_REPEATS
    for j=randperm(n)
        for v=orders(mod(rep+j-2,6)+1,:)
            [~,s]=extract1280(images{j},v); scales(j,:,v,rep)=s;
        end
    end
end
M=median(T,3); % per-image median across repeats
Mean_ms=mean(M,1)'; Median_ms=median(M,1)'; Std_ms=std(M,0,1)';
P95_ms=prctile(M,95,1)'; Speedup_vs_V1=Mean_ms(1)./Mean_ms;
Reduction_pct=100*(1-Mean_ms./Mean_ms(1)); MaxFeatureError=max(err,[],1)';
Summary=table(names,Mean_ms,Median_ms,Std_ms,P95_ms,Speedup_vs_V1,Reduction_pct,MaxFeatureError, ...
    'VariableNames',{'Version','Mean_ms','Median_ms','Std_ms','P95_ms','Speedup_vs_V1','Reduction_pct','MaxFeatureError'});
Detail=table(idx(:),rows,cols,readMs,M(:,1),M(:,2),M(:,3),err(:,1),err(:,2),err(:,3), ...
    'VariableNames',{'ImageIndex','Height','Width','Read_ms','V1_ms','V2_ms','V3_ms','V1_Error','V2_Error','V3_Error'});
ScaleMean=squeeze(mean(median(scales,4),1));
ScaleSummary=array2table(ScaleMean,'VariableNames',{'V1_ms','V2_ms','V3_ms'});
ScaleSummary.Scale=["3x3";"5x5";"7x7";"9x9"];
disp(Summary); disp(ScaleSummary);
writetable(Summary,[PREFIX '_Summary.csv']);
writetable(Detail,[PREFIX '_PerImage.csv']);
writetable(ScaleSummary,[PREFIX '_Scales.csv']);
matlabVersion=version; platform=computer;
save([PREFIX '_Results.mat'],'Summary','Detail','ScaleSummary','T','scales','err','idx', ...
    'CPU_THREADS','N_REPEATS','SEED','REPEAT_ID','FOLD_ID','matlabVersion','platform','-v7.3');
clear restoreThreads
end

function [x,s]=extract1280(I,v)
    if ndims(I)==3 && size(I,3)==3, G=rgb2gray(I); else, G=I; end
    G=uint8(G);
    x=zeros(1,1280); x(1:256)=normalizeHistExact(histcounts(double(G(:)),0:256));
    s=zeros(1,4);
    for r=1:4
        if nargout>1, t=tic; end
        switch v
            case 1, h=generalizedLBiP(G,r);
            case 2, h=fastLBiPOriginalVectorized(G,r);
            case 3, h=fastLBiPOptimized(G,r);
        end
        if nargout>1, s(r)=1000*toc(t); end
        x(r*256+(1:256))=h;
    end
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

    h = normalizeHistExact( ...
        histcounts(vals,-0.5:1:255.5));
end



function h=fastLBiPOriginalVectorized(G,radius)
    % Same algorithm as earlier 100-image profiler's fastLBiP.
    [offsets,weights]=getWeights(radius);
    G=double(G);
    [R,C]=size(G);
    if R<=2*radius || C<=2*radius
        h=normalizeHistExact(zeros(1,256)); return;
    end
    rows=(radius+1):(R-radius);
    cols=(radius+1):(C-radius);
    center=G(rows,cols);
    response=zeros(size(center));
    for k=1:size(offsets,1)
        neighbor=G(rows+offsets(k,1),cols+offsets(k,2));
        response=response+weights(k).*(neighbor>center);
    end
    response=min(response,255);
    h=normalizeHistExact(histcounts(response(:),-0.5:1:255.5));
end

function h=fastLBiPOptimized(G,radius)
    % Identical mathematical operation using uint8 image and uint16 sums.
    % No full-image double conversion, no floating-point response arrays.
    [offsets,weights]=getWeights(radius);
    [R,C]=size(G);
    if R<=2*radius || C<=2*radius
        h=normalizeHistExact(zeros(1,256)); return;
    end
    rows=(radius+1):(R-radius);
    cols=(radius+1):(C-radius);
    center=G(rows,cols);             % uint8
    response=zeros(size(center),'uint16');
    for k=1:size(offsets,1)
        neighbor=G(rows+offsets(k,1),cols+offsets(k,2)); % uint8
        mask=(neighbor>center);       % logical
        % weights are exact nonnegative integers; uint16 addition exact.
        response=response+uint16(weights(k))*uint16(mask);
    end
    % Match original 8-bit saturation rule before histogramming.
    response=min(response,uint16(255));
    h=normalizeHistExact(histcounts(response(:),-0.5:1:255.5));
end

function [offsets,weights]=getWeights(radius)
    persistent offsetCache weightCache
    assert(isscalar(radius) && radius>=1 && radius<=4 && radius==fix(radius), ...
        'Radius must be an integer 1..4');
    if isempty(offsetCache)
        offsetCache=cell(1,4);
        weightCache=cell(1,4);
    end
    if isempty(offsetCache{radius})
        order=2*radius;
        b=zeros(1,order+1);
        for k=0:order, b(k+1)=nchoosek(order,k); end
        off=zeros(0,2);
        raw=zeros(0,1);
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
            [~,ii]=max(w);
            if w(ii)>1, w(ii)=w(ii)-1; else, break; end
        end
        offsetCache{radius}=off;
        weightCache{radius}=w;
    end
    offsets=offsetCache{radius};
    weights=weightCache{radius};
end

function h=normalizeHistExact(h)
    h=double(h(:)');
    h=h/(sum(h)+eps);
    h=sqrt(h);
    h=h/(norm(h,2)+eps);
end

