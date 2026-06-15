function [paramsRC, idsPredRC, rsqRC, modelStr] = idVsdFitting(ids, vds, vgs, path,componentName,maxIter)
%==========================================================================
% idVsdFitting - Adaptive modeling and fitting of Id(Vsd, Vgs) for HEMT
%
% This function performs an adaptive fitting of the drain current (Id)
% as a function of drain-source voltage (Vds) and gate-source voltage (Vgs)
% for High Electron Mobility Transistors (HEMT).
%
% The fitting process uses a combination of:
%   - Genetic Algorithm (GA) for global optimization
%   - Levenberg-Marquardt (LM) for local refinement
%
% Multiple model configurations are generated using polynomial expansions
% of Vds and Vgs. The best model is selected based on:
%   - R-squared (R²) performance
%   - Minimal number of parameters (model simplicity)
%
% The final model is converted into a syntax compatible with LTSpice.
%
% INPUTS:
%   ids           - Measured drain current values (matrix or vector)
%   vds           - Drain-source voltage values (same size as ids)
%   vgs           - Gate-source voltage values (same size as ids)
%   path          - Folder path to save output plots and model
%   componentName - Name of the transistor/component (used for saving)
%   maxIter       - Number of optimization iterations per model
%
% OUTPUTS:
%   paramsRC      - Optimized model parameters
%   idsPredRC     - Predicted Id values from the fitted model
%   rsqRC         - Final R-squared value of the selected model
%   modelStr      - LTSpice-compatible string representation of the model
%
% Author: Salim DAHMANI / Laboratoire Ampère)
%==========================================================================
colorsPlot = {'#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30','#4DBEEE','#A2142F','#00FFFF'};
colorsPlot2 = {'#00FF00','#000000','#FF00FF','#FFFF00', '#FF0000', '#0000FF'};
func1OrderMax = 5;                         % Maximum order for function 1
func2OrderMax = 2;                         % Maximum order for function 2

idxModel = 1;                             % Index to track current model
rsqTarget = 0.998;                        % Target R-squared threshold for acceptable fit

[models, ~, initParams, lbParams, ubParams] = adaptativeHemtModel(func1OrderMax,func2OrderMax);
% Generate all HEMT model configurations and associated parameters
nbModel = length(models);            % Total number of model configurations

rsqMatrix = zeros(nbModel, maxIter);                % Matrix to store R-squared values for each model and iteration
paramsMatrix = cell(nbModel, maxIter);      % Cell array to store estimated parameters for each model and iteration

while idxModel <= nbModel
    iter = 0;
    hemtModel = models{idxModel};         % Current model
    fprintf('\n===== Model %d =====\n', idxModel);
    initialParams = initParams{idxModel};   % Guess physique
    lowerBounds = lbParams{idxModel};       % Limitations 
    upperBounds = ubParams{idxModel};       % Limitations 

    vgd = vgs - vds;
    X = [vds(:), vgd(:)];
    idMeasure = ids(:);

    % Objective function
    objectiveFunction = @(params) norm(idMeasure - hemtModel(params, X))^2;

    while (iter < maxIter)
        iter = iter + 1;

        gaOptions = optimoptions('ga', 'Display', 'off', 'MaxGenerations', 100, ...
            'PopulationSize', 50, 'FunctionTolerance', 1e-9, ...
            'InitialPopulationMatrix', initialParams);

        gaParams = ga(objectiveFunction, length(initialParams), [], [], [], [], ...
            lowerBounds, upperBounds, [], gaOptions);

        lmOptions = optimoptions('lsqcurvefit', 'Display', 'off', ...
            'Algorithm', 'levenberg-marquardt', 'TolX', 1e-6);

        paramsRC = lsqcurvefit(hemtModel, gaParams, X, idMeasure, ...
            lowerBounds, upperBounds, lmOptions);

        idsPredRC = hemtModel(paramsRC, X);
        rsq1 = 1 - sum((idMeasure - idsPredRC).^2)/sum((idMeasure - mean(idMeasure)).^2);

        fprintf('Model %d, Iteration %d, Current R²: %.6f\n', idxModel, iter, rsq1);

        rsqMatrix(idxModel,iter) = rsq1;
        paramsMatrix{idxModel,iter} = paramsRC;
    end

    idxModel = idxModel + 1;
end

[rsqMax, iRsqMax] = max(rsqMatrix, [], 2);

paramCounts = cellfun(@(f) countParams(f), models); % Evaluate model complexity by counting its parameters

valide = rsqMax >= rsqTarget; % Model wich have R²>R²_target

if any(valide)
    iValidModel = find(valide);                 % Models with R² > R_target
    minParam = min(paramCounts(iValidModel));  % Minimum number of parameters to adjust
    idx = iValidModel(paramCounts(valide) == minParam);  % Which model is chosen?
    bestModelIdx = idx;
    idxParams = iRsqMax(idx);  % Corresponding parameter index
else
    warning('No model with R² >= Rsq_target. Best approximate model selected.');
    [~, idx] = max(rsqMax);    % Select model with the highest R²
    bestModelIdx = idx;
    idxParams = iRsqMax(idx);  % Corresponding parameter index
end


% Final results
hemtModel = models{bestModelIdx};
paramsRC = paramsMatrix{bestModelIdx,idxParams}; % take the parameters of the best R² of the selected model
idsPredRC = hemtModel(paramsRC, X);

SStot = sum((idMeasure - mean(idMeasure)).^2);
SSres = sum((idMeasure - idsPredRC).^2);
rsqRC = 1 - SSres / SStot;

% Plot
figure
hold on;

% Display final R² value on the figure
text(0.5, 0.95, ['R^2 = ' num2str(rsqRC, '%.4f')], ...
    'Units', 'normalized', 'FontSize', 14);

uniqueVgs = unique(round(vgs));
k = 1; o = 1;

for j = 1:numel(uniqueVgs)
    idx = round(vgs) == uniqueVgs(j);

    % Choose the color
    if uniqueVgs(j) > 0 && uniqueVgs(j) <= 8
        couleure = colorsPlot{o};
        o = o + 1;
    else
        couleure = colorsPlot2{k};
        k = k + 1;
    end

    % Measurements: filled markers
    scatter(X(idx,1), idMeasure(idx), 20, ...
        'MarkerFaceColor', couleure, ...
        'MarkerEdgeColor', 'none', ...
        'DisplayName', ['V_{gs} = ' num2str(uniqueVgs(j))]);
end

% Model: empty markers
scatter(X(:,1), idsPredRC, 20, ...
    'MarkerFaceColor', 'r', ...
    'MarkerEdgeColor', 'r', ...
    'LineWidth', 1, ...
    'Marker', 'o', ...
    'DisplayName', 'Fitted model');
xlim ([min(min(X(:,1))),0])

% Formatting
xlabel('V_{ds} (V)');
ylabel('I_{d} (A)');
grid on;
legend('Location', 'southeast');
title('')
ylim auto

% Save figure
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);

saveas(gcf, fullfile(path, strcat(string(componentName),'_model\', 'Isd_Vsd_model', ".pdf")));
saveas(gcf, fullfile(path, strcat(string(componentName),'_model\', 'Isd_Vsd_model', ".png")));

% Retrieve the model as a string
modelStrOriginal = func2str(hemtModel);
modelStr = modelStrOriginal;  % working copy

% Successive replacements
% 1. p(i) -> ki
modelStr = regexprep(modelStr, 'params\((\d+)\)', '${sprintf(''k%d%d'', str2double($1), str2double($1))}');

% 2. .*, ./ -> *, /
modelStr = strrep(modelStr, '.*', '*');
modelStr = strrep(modelStr, './', '/');
modelStr = strrep(modelStr, '.^', '**');

% 3. X(:,2) -> v(gate,source)
modelStr = strrep(modelStr, 'X(:,2)', 'v(gate_in,drain_in)');

% 4. X(:,1) -> v(drain,source)
modelStr = strrep(modelStr, 'X(:,1)', 'v(drain_in,source_in)');

% 5. **1 -> removed
modelStr = strrep(modelStr, '**1', '');

% 6. *V()**0 -> removed
modelStr = regexprep(modelStr, '\*(v\(([^)]*)\)\)\*\*0', '');

% 7. Remove '@(k,X)' at the beginning if present
modelStr = regexprep(modelStr, '^@\([^\)]+\)\s*', '');
end


function nbParams = countParams(modelHandle)
% Evaluate model complexity by counting its parameters
% Input:
%   - modelHandle: anonymous function representing the model
% Output:
%   - nbParams: number of unique parameters used in the model

% Convert the function handle to its string representation
modelStr = func2str(modelHandle);

% Use regular expression to extract all parameter indices (e.g., params(1), params(2), ...)
tokens = regexp(modelStr, 'params\((\d+)\)', 'tokens');

% Convert extracted indices from string to numeric and remove duplicates
indices = unique(cellfun(@(c) str2double(c{1}), tokens));

% Count the number of unique parameters
nbParams = length(indices);
end

function [models, models_str, initParamsAll, lbAll, ubAll] = adaptativeHemtModel(func1OrderMax, func2OrderMax)
% Generates a set of adaptive HEMT models based on polynomial orders for Vds and Vgs
% Each model is constructed using a combination of genetic optimization and Levenberg-Marquardt fitting
% Inputs:
%   - func1OrderMax: maximum polynomial order for Vds (f1)
%   - func2OrderMax: maximum polynomial order for Vgs (f2)
% Outputs:
%   - models: cell array of anonymous functions representing each model
%   - models_str: string representations of the models
%   - initParamsAll: initial parameter guesses for optimization
%   - lbAll: lower bounds for parameters
%   - ubAll: upper bounds for parameters

models = {};         % Store anonymous function models
models_str = {};     % Store string representations of models
initParamsAll = {};  % Store initial parameter guesses
lbAll = {};          % Store lower bounds for parameters
ubAll = {};          % Store upper bounds for parameters

iBase = 5;  % Base offset for parameters (first 4 are fixed, starting from index 1)

% ---- Loop over odd orders of f1 (Vds polynomial)
for orderF1 = 1:func1OrderMax
    if mod(orderF1, 2) == 0
        continue; % Skip even orders
    end

    % ------ Construct f1(Vds) = sum(ai * Vds^i), for i = 1 to orderF1
    termF1 = cell(orderF1, 1);
    for i = 1:orderF1
        termF1{i} = sprintf('params(%d) * X(:,1).^%d', iBase + i - 1, i);
    end
    polyF1 = strjoin(termF1, ' + ');  % Join terms into a single expression

    % ------ Loop over all orders of f2 (Vgs polynomial)
    for ordreF2 = 1:func2OrderMax
        % ------ Construct f2(Vgs) = sum(bj * Vgs^j), for j = 0 to ordreF2
        termesF2 = cell(ordreF2 + 1, 1);
        for j = 0:ordreF2
            idx = iBase + orderF1 + j;
            termesF2{j+1} = sprintf('params(%d) * (X(:,2)).^%d', idx, j);
        end
        polyF2 = strjoin(termesF2, ' + ');

        % ------ Full model expression as an anonymous function
        modelStr = sprintf(['@(params,X) params(1) .* log(1 + exp((X(:,2) - (params(2) + params(3)*X(:,2))) ./ params(4))) .* ' ...
            '(%s) ./ (1 + max(%s,0.2))'], polyF1, polyF2);

        models{end+1} = eval(modelStr);       % Evaluate and store the function
        models_str{end+1} = modelStr;         % Store the string version

        % ------ Initialize parameters and define bounds
        total_params = 4 + orderF1 + (ordreF2 + 1);  % 4 base + f1 terms + f2 terms
        initParamsAll{end+1} = ones(1, total_params);           % Initial guess: all ones
        lbAll{end+1} = -ones(1, total_params) * 100;            % Lower bounds: -100
        ubAll{end+1} =  ones(1, total_params) * 100;            % Upper bounds: +100
    end
end

end