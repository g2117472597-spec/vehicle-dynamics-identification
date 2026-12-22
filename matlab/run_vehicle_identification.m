function run_vehicle_identification(outputDir, noiseFile, trialCount)
% Run all course report experiments with Base MATLAB.
% An optional MAT file supplies mainNoise and extendedNoise, shaped
% 3001-by-4-by-128 (time, independent channels, trial).
if nargin < 1, outputDir = "matlab_results"; end
if nargin < 3, trialCount = 128; end
if nargin < 2
    noiseFile = fullfile(fileparts(mfilename('fullpath')),'vehicle_noise.mat');
    if trialCount ~= 128 || ~isfile(noiseFile), noiseFile = ""; end
end
validateattributes(trialCount, {'numeric'}, {'scalar','integer','positive'});
if ~isfolder(outputDir), mkdir(outputDir); end

% BEGIN COURSE SETUP
car = struct('dt',0.02,'m',1500,'Iz',2500,'lf',1.2,'lr',1.6,'u',15);
t = (0:3000)'*car.dt;
rich = 0.03*sin(2*pi*0.25*t)+0.015*sin(2*pi*0.8*t);
held = rich;
held(t >= 17 & t < 31) = 0.025;
settings = struct('window',100,'threshold',1e-6,'fastSteps',100);
methods = ["RLS","FF-RLS","G-FF","G-DF"];
mainNoise = randn(RandStream('mt19937ar','Seed',20261205),numel(t),4,trialCount);
extendedNoise = randn(RandStream('mt19937ar','Seed',20261217),numel(t),4,trialCount);
if strlength(noiseFile) > 0
    noise = load(noiseFile,'mainNoise','extendedNoise');
    mainNoise = noise.mainNoise;
    extendedNoise = noise.extendedNoise;
    assert(isequal(size(mainNoise),size(extendedNoise)) && ...
        size(mainNoise,1)==numel(t) && size(mainNoise,2)==4 && ...
        size(mainNoise,3)==trialCount,'Invalid paired noise bank dimensions.');
end

% Each configuration uses the same sample stream across methods.
base = { "A",rich,0.05,0,false; "B",held,0.05,0,false;
         "C",held,0.10,1,false; "D",held,0.10,1,true;
         "output_only",held,0.10,0,false };
allMain = cell(size(base,1)+6,1);
for scenario = 1:size(base,1)
    [tag,turn,accNoise,scale,saturation] = deal(base{scenario,:});
    [allMain{scenario}, trace] = evaluate(tag,"baseline",turn,25,accNoise, ...
        scale,saturation,mainNoise,settings,car,t,methods,false);
    if tag == "C"
        showTrajectory(trace,t,outputDir,trialCount,methods);
    end
end
% END COURSE SETUP

% Main ablations use the same batch as scenario C.
cfg = settings;
cfg.fastSteps = 0;
[k,~] = evaluate("C","slow_only",held,25,.10,1,false,mainNoise,cfg,car,t,methods,false);
k = k(k.Method=="G-DF",:);
k.Method(:) = "G-SF";
allMain{6} = k;
pos = 6;
for v = [5e-7 2e-6 5e-6]
    cfg = settings;
    cfg.threshold = v;
    pos = pos+1;
    allMain{pos} = evaluate("threshold",string(v),held,25,.10,1, ...
        false,mainNoise,cfg,car,t,methods,false);
end
for step = [22 28]
    pos = pos+1;
    allMain{pos} = evaluate("shifted_step",string(step),held,step,.10,1, ...
        false,mainNoise,settings,car,t,methods,false);
end
primary = vertcat(allMain{:});

% Independent batch. One factor changes in each group.
sweeps = {"regressor_noise",[0 .5 1 1.5 2]; "window",[50 100 150 200];
          "fast_duration",[0 50 100 150 200]; "temporal_noise",[0 1]};
extended = cell(16,1);
pos = 0;
for group = 1:size(sweeps,1)
    label = sweeps{group,1};
    for value = sweeps{group,2}
        cfg = settings;
        scale = 1;
        noise = extendedNoise;
        switch label
            case "regressor_noise"
                scale = value;
            case "window"
                cfg.window = value;
            case "fast_duration"
                cfg.fastSteps = value;
            case "temporal_noise"
                if value == 1
                    rho = exp(-car.dt/0.20);
                    for j = 2:numel(t)
                        noise(j,:,:) = rho*noise(j-1,:,:) + ...
                            sqrt(1-rho^2)*extendedNoise(j,:,:);
                    end
                end
        end
        pos = pos+1;
        extended{pos} = evaluate(label,string(value),held,25,.10,scale, ...
            false,noise,cfg,car,t,methods,true);
    end
end
second = vertcat(extended{:});
writetable(primary,fullfile(outputDir,'main_trials.csv'));
writetable(second,fullfile(outputDir,'extended_trials.csv'));
writetable(groupSummary(primary),fullfile(outputDir,'main_summary.csv'));
writetable(groupSummary(second),fullfile(outputDir,'extended_summary.csv'));
writetable(pairedIntervals(primary,second),fullfile(outputDir,'paired_intervals.csv'));
writetable(pairedCounts(primary,second),fullfile(outputDir,'paired_counts.csv'));
showSummaries(primary,second,outputDir,methods);
fprintf('MATLAB results saved to %s\n',outputDir);
end

function [rows, trace] = evaluate(group,setting,turn,step,accNoise,scale, ...
        saturation,noise,cfg,car,t,methods,predict)
[truth, reference] = referencePlant(turn,step,saturation,car,t);
nt = size(noise,3);
metrics = zeros(nt*4,10);
trace = struct('theta',zeros(numel(t),2,4,nt),'gamma',zeros(numel(t),nt), ...
    'turn',turn,'truth',truth);
validationTime = t(1:601);
validationTurn = 0.023*sin(2*pi*.36*validationTime)+ ...
    0.011*sin(2*pi*.67*validationTime+.45);
finalTarget = truth(end,:);
[validationState, validationAy] = vehicle_model(validationTurn, ...
    repmat(finalTarget,601,1),false,car);
validationPhi = slipAngles(validationTurn,validationState,car);
pre = t >= 12 & t < 17;
post = t >= 32 & t < 45;
held = find(t >= 22 & t < 25);
readout = find(t >= 47,1);
for trial = 1:nt
    draw = noise(:,:,trial);
    sensedTurn = turn + scale*0.0008*draw(:,2);
    sensedState = reference.state + scale*draw(:,3:4).*[0.025 0.002];
    phi = slipAngles(sensedTurn,sensedState,car);
    y = car.m*(reference.ay+accNoise*draw(:,1))/1000;
    [theta,gate,gamma] = vehicle_rls(phi,y,cfg.window,cfg.threshold,cfg.fastSteps);
    if group == "C" && setting == "baseline"
        trace.theta(:,:,:,trial) = theta;
        trace.gamma(:,trial) = gamma;
    end
    for method = 1:4
        q = theta(:,:,method);
        id = (trial-1)*4+method;
        drift = norm(q(held(end),:)-q(held(1),:));
        openFraction = 1;
        if method > 2, openFraction = mean(gate(held)); end
        metrics(id,1:5) = [mean(std(q(pre,:),0,1)), ...
            sqrt(mean((q(post,:)-truth(post,:)).^2,'all')), ...
            firstTracking(t,q,truth,step),drift,openFraction];
        metrics(id,6:10) = NaN;
        if predict
            final = q(readout,:);
            metrics(id,10) = rmsError((final-finalTarget)./finalTarget);
            conditional = 1000/car.m*(validationPhi*final');
            metrics(id,6) = rmsError(conditional-validationAy);
            [metrics(id,7),metrics(id,8),metrics(id,9)] = ...
                predictOpen(final,validationTurn,validationState,validationAy,car);
        end
    end
end
rows = table(repmat(group,nt*4,1),repmat(setting,nt*4,1), ...
    repmat(methods(:),nt,1),repelem((1:nt)',4), ...
    'VariableNames',{'Experiment','Setting','Method','Trial'});
rows = [rows array2table(metrics,'VariableNames',{'PreStd','PostRMSE','Delay', ...
    'Drift','GateOpen','ConditionalAy','OpenAy','OpenYaw','Stable','RelativeRMSE'})];
end

function [truth, reference] = referencePlant(turn,step,saturation,car,t)
truth = repmat([80 90],numel(t),1);
changed = t >= step;
truth(changed,:) = repmat([56 67.5],nnz(changed),1);
[state,ay] = vehicle_model(turn,truth,saturation,car);
reference = struct('state',state,'ay',ay);
end

function phi = slipAngles(turn,state,car)
vy = state(:,1);
r = state(:,2);
phi = [turn-(vy+car.lf*r)/car.u, -(vy-car.lr*r)/car.u];
end

function delay = firstTracking(t,theta,truth,step)
% 101 consecutive points span 2 s at 50 Hz.
use = find(t >= step & t <= 52);
ok = all(abs(theta(use,:)-truth(use,:))./truth(use,:) <= .05,2);
at = find(conv(double(ok),ones(101,1),'valid')==101,1);
delay = NaN;
if ~isempty(at), delay = t(use(at))-step; end
end

function [ayError,yawError,stable] = predictOpen(stiff,turn,stateRef,ayRef,car)
Cf = 1000*stiff(1);
Cr = 1000*stiff(2);
q = car.lr*Cr-car.lf*Cf;
A = [-(Cf+Cr)/(car.m*car.u), -car.u+q/(car.m*car.u);
     q/(car.Iz*car.u), -(car.lf^2*Cf+car.lr^2*Cr)/(car.Iz*car.u)];
stable = trace(A) < 0 && det(A) > 0;
ayError = NaN;
yawError = NaN;
if stable
    [state,ay] = vehicle_model(turn,repmat(stiff,numel(turn),1),false,car);
    ayError = rmsError(ay-ayRef);
    yawError = rmsError(state(:,2)-stateRef(:,2));
end
end

function value = rmsError(error)
value = sqrt(mean(error.^2));
end

function summary = groupSummary(rows)
[g,experiment,setting,method] = findgroups(rows.Experiment,rows.Setting,rows.Method);
summary = table(experiment,setting,method,splitapply(@mean,rows.PreStd,g), ...
    splitapply(@mean,rows.PostRMSE,g),splitapply(@countSuccess,rows.Delay,g), ...
    splitapply(@medianFinite,rows.Delay,g),splitapply(@mean,rows.Drift,g), ...
    splitapply(@mean,rows.GateOpen,g),splitapply(@medianFinite,rows.ConditionalAy,g), ...
    splitapply(@medianFinite,rows.OpenAy,g),splitapply(@medianFinite,rows.OpenYaw,g), ...
    splitapply(@(x)sum(x==1),rows.Stable,g), ...
    'VariableNames',{'Experiment','Setting','Method','PreStd','PostRMSE', ...
    'Success','MedianDelay','Drift','GateOpen','ConditionalAy','OpenAy','OpenYaw','Stable'});
end

function n = countSuccess(delay)
n = sum(isfinite(delay));
end

function value = medianFinite(x)
value = median(x(isfinite(x)));
end

function out = pairedIntervals(primary,second)
data = [primary(primary.Setting=="baseline",:); ...
        second(second.Experiment=="regressor_noise"|second.Experiment=="temporal_noise",:)];
[g,experiment,setting] = findgroups(data.Experiment,data.Setting);
out = table();
stream = RandStream('mt19937ar','Seed',18265);
for j = 1:max(g)
    ff = sortrows(data(g==j & data.Method=="FF-RLS",:),'Trial');
    gated = sortrows(data(g==j & data.Method=="G-DF",:),'Trial');
    draws = randi(stream,height(ff),10000,height(ff));
    diff = [double(isfinite(gated.Delay))-double(isfinite(ff.Delay)), ...
        gated.PostRMSE-ff.PostRMSE,gated.ConditionalAy-ff.ConditionalAy];
    for k = 1:3
        metric = ["SuccessRate","PostRMSE","ConditionalAy"];
        x = diff(:,k);
        if all(isfinite(x))
            q = prctile(mean(x(draws),2),[2.5 97.5]);
            row = table(experiment(j),setting(j),metric(k),mean(x),q(1),q(2), ...
                'VariableNames',{'Experiment','Setting','Metric','Difference','Lower','Upper'});
            out = [out; row]; %#ok<AGROW>
        end
    end
end
end

function out = pairedCounts(primary,second)
% Keep the same noise realization on each side of a comparison.
main = primary(primary.Experiment=="C",:);
other = second(second.Experiment=="regressor_noise" & second.Setting=="1",:);
out = table();
for j = 1:3
    batches = ["main","main","independent"];
    reference = ["FF-RLS","G-SF","FF-RLS"];
    data = main;
    if j == 3, data = other; end
    a = sortrows(data(data.Method==reference(j),:),'Trial');
    b = sortrows(data(data.Method=="G-DF",:),'Trial');
    assert(isequal(a.Trial,b.Trial));
    okA = isfinite(a.Delay);
    okB = isfinite(b.Delay);
    both = okA & okB;
    dt = b.Delay(both)-a.Delay(both);
    nAy = NaN; nYaw = NaN; nStable = NaN;
    if j == 3
        nStable = sum(a.Stable==1 & b.Stable==1);
        nAy = sum(b.OpenAy < a.OpenAy);
        nYaw = sum(b.OpenYaw < a.OpenYaw);
    end
    row = table(batches(j),reference(j),sum(both),sum(okA & ~okB), ...
        sum(~okA & okB),sum(~okA & ~okB),median(dt),sum(dt<0), ...
        sum(b.PostRMSE < a.PostRMSE),sum(b.PostRMSE > a.PostRMSE), ...
        nStable,nAy,nYaw,'VariableNames',{'Batch','Reference','Both', ...
        'ReferenceOnly','GDFOnly','Neither','MedianPairedDelayChange', ...
        'GDFFaster','GDFLowerRMSE','GDFHigherRMSE','BothStable', ...
        'GDFLowerOpenAy','GDFLowerOpenYaw'});
    out = [out; row]; %#ok<AGROW>
end
end

function showTrajectory(trace,t,out,nt,methods)
fig = figure('Visible','off','Position',[100 100 1080 820]);
layout = tiledlayout(fig,4,1,'TileSpacing','compact');
nexttile(layout);
plot(t,1000*trace.turn); ylabel('Steering (mrad)'); xlim([9 52]); grid on
nexttile(layout);
semilogy(t,max(median(trace.gamma,2),1e-8)); hold on
yline(1e-6,'--'); ylabel('Min. eigenvalue'); xlim([9 52]); grid on
for a = 1:2
    nexttile(layout);
    stairs(t,trace.truth(:,a),'k--','DisplayName','Reference'); hold on
    for method = 1:4
        m = median(reshape(trace.theta(:,a,method,:),numel(t),nt),2);
        plot(t,m,'DisplayName',methods(method));
    end
    xlim([9 52]); grid on; ylabel(sprintf('Axle %d (kN/rad)',a))
    if a == 1, legend('Location','northoutside','Orientation','horizontal'); end
end
xlabel('Time (s)'); exportgraphics(fig,fullfile(out,'trajectory.png'),'Resolution',180);
close(fig)
end

function showSummaries(primary,second,out,methods)
main = groupSummary(primary);
fig = figure('Visible','off','Position',[100 100 1060 410]);
layout = tiledlayout(fig,1,2);
cases = ["A","B","C","D"];
values = zeros(4,4,2);
for j = 1:4
    for k = 1:4
        pick = main.Experiment==cases(j) & main.Setting=="baseline" & main.Method==methods(k);
        values(j,k,1) = main.PostRMSE(pick);
        values(j,k,2) = main.Success(pick);
    end
end
for plotId = 1:2
    nexttile(layout); bar(categorical(cases,cases),values(:,:,plotId)); grid on
    label = ["Parameter RMSE (kN/rad)","Successful trials"];
    ylabel(label(plotId))
end
legend(methods,'Location','northoutside','Orientation','horizontal');
exportgraphics(fig,fullfile(out,'main_comparison.png'),'Resolution',180);
close(fig)

groups = ["regressor_noise","window","fast_duration"];
items = {[0 .5 1 1.5 2],[50 100 150 200],[0 50 100 150 200]};
labels = ["Regressor noise scale","Window (s)","Fast duration (s)"];
s = groupSummary(second);
fig = figure('Visible','off','Position',[100 100 1100 460]);
layout = tiledlayout(fig,1,3);
for j = 1:3
    nexttile(layout); hold on
    x = items{j};
    for method = 2:4
        [~,idx] = ismember(string(x),s.Setting(s.Experiment==groups(j) & s.Method==methods(method)));
        choices = s.Success(s.Experiment==groups(j) & s.Method==methods(method));
        unit = 1;
        if j > 1, unit = .02; end
        plot(x*unit,choices(idx),'o-','DisplayName',methods(method));
    end
    xlabel(labels(j)); ylabel('Successful trials'); grid on
end
legend('Location','southoutside','Orientation','horizontal');
exportgraphics(fig,fullfile(out,'extended_comparison.png'),'Resolution',180);
close(fig)
end
