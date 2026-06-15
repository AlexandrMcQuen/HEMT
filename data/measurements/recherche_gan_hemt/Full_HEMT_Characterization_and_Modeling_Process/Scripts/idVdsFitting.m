function [params, idsPred, Err, RsqFinal, modelStr] = idVdsFitting(ids, vds, vgs, vth, b, path, componentName,maxIters)

%==========================================================================
% idVdsFitting - Adaptive modeling and fitting of Id(Vds, Vgs) for HEMT devices
%
% This function performs adaptive curve fitting of the drain current (Id)
% as a function of drain-source voltage (Vds) and gate-source voltage (Vgs)
% for High Electron Mobility Transistors (HEMT).
%
% The fitting process uses a hybrid optimization strategy:
%   - Genetic Algorithm (GA) for global search
%   - Levenberg-Marquardt (LM) for local refinement
%
% Multiple model structures are generated using polynomial expansions
% of Vds and Vgs, parameterized by threshold voltage (Vth) and a shaping
% factor (b). The best model is selected based on:
%   - R-squared (R²) performance
%   - Minimal number of parameters (model simplicity)
%
% The final model is converted into a syntax compatible with LTSpice.
%
% INPUTS:
%   ids           - Measured drain current values (vector or matrix)
%   vds           - Drain-source voltage values (same size as ids)
%   vgs           - Gate-source voltage values (same size as ids)
%   vth           - Threshold voltage of the HEMT device
%   b             - Shaping factor used in the model generation
%   path          - Folder path to save output plots and model string
%   componentName - Name of the transistor/component (used for saving)
%   maxIters      - Number of optimization iterations per model
%
% OUTPUTS:
%   params        - Optimized model parameters
%   idsPred       - Predicted Id values from the fitted model
%   Err           - Sum of squared errors between prediction and measurement
%   RsqFinal      - Final R-squared value of the selected model
%   modelStr      - LTSpice-compatible string representation of the model
%
% Author: Salim DAHMANI / Laboratoire Ampère)
%==========================================================================


colorsPlot = {'#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30','#4DBEEE','#A2142F','#00FFFF'};
colorsPlot2 = {'#00FF00','#000000','#FF00FF','#FFFF00', '#A2142F', '#0000FF','#77AC30'};

% --- Initialisation ---
rsqTarget = 0.995;
func1OrderMin = 1;
func1OrderMax = 3;

func2OrderMin = 1;
func2OrderMax = 3;

vgs = round(vgs);

% Prepare input matrix [Vds, Vgs]
X1 = [vds(:), vgs(:)];          % Combine Vds and Vgs into input matrix
valid = ~any(isnan(X1), 2);     % Identify rows without NaNs
X = X1(valid, :);               % Keep only valid rows
idsMeasure = ids(:);                % Flatten Id measurements
idsMeasure = idsMeasure(valid);         % Keep only valid Id values

% --- Modèles HEMT ---
models = adaptativeModel(vth, b, func1OrderMax, func1OrderMin, func2OrderMax, func2OrderMin); % Generate all the planned models
nbModels = length(models); % Total number of model combinations

% Preallocate containers for results
RsqMatrix = zeros(nbModels, maxIters);        % R-squared values for each model and iteration
paramsMatrix = cell(nbModels, 1);             % Parameters from each iteration

for m = 1:nbModels
    hemtModelTry = models{m};
    nbParams = countParams(hemtModelTry); % Find the number of parameters of the model
    objectiveFunction = @(params) norm(idsMeasure - hemtModelTry(params, X))^2; % Calculate squared error between measured and predicted values

    initialParams = ones(1, nbParams); % Initialize parameters to ones
    lowerBounds = -inf(1, nbParams);   % Set no lower bounds (−∞) for parameters
    upperBounds = inf(1, nbParams);    % Set no upper bounds (+∞) for parameters

    paramsSet = zeros(maxIters, nbParams);  % Store all parameters of a model

    fprintf('\n===== Model %d =====\n', m);

    for iter = 1:maxIters
        gaOptions = optimoptions('ga', 'Display', 'off', 'MaxGenerations', 200, ...
            'PopulationSize', 10*nbParams, 'FunctionTolerance', 1e-9, ...
            'InitialPopulationMatrix', initialParams);
        gaParams = ga(objectiveFunction, nbParams, [], [], [], [], lowerBounds, upperBounds, [], gaOptions);

        lmOptions = optimoptions('lsqcurvefit', 'Display', 'off', 'Algorithm', 'levenberg-marquardt', 'TolX', 1e-6);
        paramsTry = lsqcurvefit(hemtModelTry, gaParams, X, idsMeasure, lowerBounds, upperBounds, lmOptions);

        idsTry = hemtModelTry(paramsTry, X);
        rsq = 1 - sum((idsMeasure - idsTry).^2) / sum((idsMeasure - mean(idsMeasure)).^2);

        paramsSet(iter, :) = paramsTry;
        RsqMatrix(m, iter) = rsq;

        fprintf('Model %d,  Iteration %d, R² = %.6f\n',m, iter, rsq);
    end

    paramsMatrix{m} = paramsSet;
end

% Final selection
[RsqMaxPerModele, idxModelePerIter] = max(RsqMatrix, [], 2);
paramCounts = cellfun(@(f) countParams(f), models); % Compute the parameters number
valide = RsqMaxPerModele >= rsqTarget; % Models wich have R²>R²_target

if any(valide)
    modelIndicesValide = find(valide); % % Models wich have R²>R²_target
    minParam = min(paramCounts(valide)); % Minimum number of parameters
    candidats = modelIndicesValide(paramCounts(valide) == minParam); % Chosen model

    if numel(candidats) > 1
        [RsqBestCandidats, idxBestCandidat] = max(RsqMaxPerModele(candidats));
        iBestModel = candidats(idxBestCandidat);              % Best model index
        idxBestIter = idxModelePerIter(iBestModel);           % RsqMax corresponding matrix
    else
        % Only one Selected model
        iBestModel = candidats;
        idxBestIter = idxModelePerIter(iBestModel);
        RsqBestCandidats = RsqMaxPerModele(iBestModel);
    end
    fprintf('\n Selected model: #%d (R² = %.6f, iteration = %d)\n', ...
        iBestModel, RsqBestCandidats, idxBestIter);
else
    [RsqBestGlobal, iBestModel] = max(RsqMaxPerModele);
    idxBestIter = idxModelePerIter(iBestModel);
    warning(' No model with R² >= Rsq_target. Best approximate model selected (R² = %.6f).', RsqBestGlobal);

end

% Final results
hemtModel = models{iBestModel};  % Select the best model based on performance

% Get parameters from the iteration with the best R² for the selected model
params = paramsMatrix{iBestModel}(idxModelePerIter(candidats), :);

% Predict Ids using the selected model and parameters
idsPred = hemtModel(params, X);

% Compute residuals (prediction error)
residuals = idsPred - idsMeasure;

% Compute error metrics
Err = sum(residuals.^2);                              % Sum of squared errors
SStot = sum((idsMeasure - mean(idsMeasure)).^2);      % Total sum of squares
SSres = sum((idsMeasure - idsPred).^2);               % Residual sum of squares
RsqFinal = 1 - SSres / SStot;                          % Final R-squared value

% Convert model function to string (for display)
modelStr = func2str(hemtModel);


% Plot
figure; hold on;  % Create new figure and hold for multiple plots

% Display final R² value on the figure
text(0.5, 0.9, ['R^2 = ' num2str(RsqFinal, '%.4f')], ...
    'Units', 'normalized', 'FontSize', 16);

% Initialize color indices
k = 1; o = 1;

% Get unique rounded Vgs values and count them
nRVgs = unique(round(vgs(~isnan(vgs))));
nVgs = numel(nRVgs);

% Plot measured data for each Vgs curve
for iRVgs = 1:nVgs
    iVgs = round(X(:,2)) == nRVgs(iRVgs);  % Select rows where Vgs matches current value
    if sum(iVgs) == 0, continue; end       % Skip if no data for this Vgs

    % Choose color depending on Vgs range
    if nRVgs(iRVgs) > 0 && nRVgs(iRVgs) <= 8 && o <= size(colorsPlot,1)
        color = colorsPlot{o}; o = o + 1;
    else
        color = colorsPlot2{k}; k = k + 1;
    end

    % Plot measured Ids for this Vgs
    scatter(X(iVgs,1), idsMeasure(iVgs), 15, ...
        'filled', 'MarkerFaceColor', color, ...
        'MarkerEdgeColor', 'none', ...
        'DisplayName', ['V_{gs} = ' num2str(nRVgs(iRVgs)) ' V']);
end

% Plot predicted Ids from the model
scatter(X(:,1), idsPred, 10, ...
    'filled', 'MarkerFaceColor', 'r', ...
    'MarkerEdgeColor', 'r', ...
    'DisplayName', 'Model');

% Add labels, legend, title, and axis limits
xlabel('V_{ds} (V)');
ylabel('I_{d} (A)');
grid on;
legend('show', 'Location', 'best');
title('');
xlim([0, max(X(:,1))]);

set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);

saveas(gcf, fullfile(path, strcat(string(componentName),'_model'),strcat('Ids_Vds_model', ".pdf")));
saveas(gcf, fullfile(path, strcat(string(componentName),'_model'),strcat('Ids_Vds_model', ".png")));

% Modify structure to ensure compatibility with LTSpice simulation input
% 1. p(i) -> ki
modelStr = regexprep(modelStr, 'p\((\d+)\)', 'k$1');

% 2. .*, ./ -> *, /
modelStr = strrep(modelStr, '.*', '*');
modelStr = strrep(modelStr, './', '/');
modelStr = strrep(modelStr, '.^', '**');

% 3. X(:,2) -> v(gate,source)
modelStr = strrep(modelStr, 'X(:,2)', 'v(gate_in,source_in)');

% 4. X(:,1) -> v(drain,source)
modelStr = strrep(modelStr, 'X(:,1)', 'v(drain_in,source_in)');

% 5. **1 -> un vide
modelStr = strrep(modelStr, '**1', '');

% 6. *V()**0 -> par un vide
modelStr = regexprep(modelStr, '*v\(([^)]*)\)\*\*0', '');

% 5. Supprimer '@(k,X)' au début si présent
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

% Extract all occurrences of p(i), where i is a digit (parameter reference)
tokens = regexp(modelStr, 'p\(\d+\)', 'match');

% Keep only unique parameter references
iParams = unique(tokens);

% Count the number of distinct parameters used in the model
nbParams = length(iParams);
end

function models = adaptativeModel(vth, b, func1OrderMax, func1OrderMin, func2OrderMax, func2OrderMin)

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

models = {};  % Initialize cell array to store all generated models

% Loop over all combinations of function orders
for ordreF1 = func1OrderMin:func1OrderMax
    for ordreF2 = func2OrderMin:func2OrderMax

        % Indexing for separating f1 and f2 coefficients in parameter vector p
        iF1start = 2;
        iF1end = iF1start + ordreF1;
        iF2Start = iF1end + 1;

        % Generate terms for polynomial f1(X(:,2)) using p(i) * Vgs^i
        termesF1 = arrayfun(@(i) sprintf('p(%d).*X(:,2).^%d', iF1start + i, i), ...
            0:ordreF1, 'UniformOutput', false);
        polyF1 = strjoin(termesF1, ' + ');

        % Define f1 as a soft-rectified polynomial times Vds
        f1Str = sprintf('max((%s), 0.2).*X(:,1)', polyF1);

        % Generate terms for polynomial f2(X(:,2)) using p(j) * Vgs^j
        termesF2 = arrayfun(@(j) sprintf('p(%d).*X(:,2).^%d', iF2Start + j, j), ...
            0:ordreF2, 'UniformOutput', false);
        polyF2 = strjoin(termesF2, ' + ');

        % Construct the full model expression as a string
        modelStr = sprintf([ ...
            '@(p,X) p(1) * log(1 + exp((X(:,2) - %g)/%g)) .* X(:,1) ./ ' ...
            '(1 + %s) .* (%s)'], vth, b, f1Str, polyF2);

        % Evaluate the model string and store the resulting function handle
        models{end+1} = eval(modelStr); %#ok<AGROW>
    end
end
end
