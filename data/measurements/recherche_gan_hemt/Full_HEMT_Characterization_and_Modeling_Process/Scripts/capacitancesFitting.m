function [estimatedParams,rsqValues,cPred,qFunction] = capacitancesFitting(path,vds,cMeasurements,iFile,componentName,maxIteration)
%==========================================================================
% capacitancesFitting - Adaptive fitting of HEMT capacitance curves
%
% This function fits measured capacitance data (Cgd, Cgs, or Cds) as a 
% function of drain-source voltage (Vds) using a sum of sigmoid functions.
% The fitting process combines:
%   - Genetic Algorithm (GA) for global optimization
%   - Levenberg-Marquardt (LM) for local refinement
%
% The model structure is incrementally complexified by increasing the 
% number of sigmoid terms until the R² target is reached or the maximum 
% number of iterations is exceeded.
%
% The function also computes the symbolic integral of the fitted model 
% (Q(Vds)) and returns it as a string compatible with LTSpice.
%
% INPUTS:
%   path          - Folder path to save output plots and model string
%   vds           - Drain-source voltage values (vector)
%   cMeasurements - Measured capacitance values (same size as vds)
%   iFile         - Index indicating which capacitance is being fitted:
%                     1 = Cgd, 2 = Cgs, 3 = Cds
%   componentName - Name of the transistor/component (used for saving)
%   maxIteration  - Maximum number of optimization iterations per model
%
% OUTPUTS:
%   estimatedParams - Optimized model parameters
%   rsqValues       - R² values obtained during fitting iterations
%   cPred           - Predicted capacitance values from the fitted model
%   qFunction       - Symbolic expression of Q(Vds) (integrated capacitance)
%==========================================================================
% Author: Salim Dahmani

% Define bounds for capacitance and voltage
cMin = min(cMeasurements);
cMax = max(cMeasurements);
vMin = min(vds);
vMax = max(vds);

maxSigmoides = 2; % Maximum number of sigmoid terms to try
idx = 0;

while idx < maxSigmoides
    idx = idx + 1;

    % Generate model and initial parameters for current sigmoid count
    [cHemtModel, initialParams, lb, ub, rsqTarget, capaName, qFunction] = adaptativeHemtModel(cMin, cMax, vMin, vMax, idx, iFile);

    X = [vds(:)]; % Ensure input is a column vector
    cMeasurements = cMeasurements(:); % Ensure measurements are column vector

    iteration = 0;
    parametres = [];
    RsqHistory = [];
    iterHistory = [];
    allParams = [];
    rsqValues = [];
    rsq = 0;

    % Optimization loop
    while rsq < rsqTarget && iteration < maxIteration
        iteration = iteration + 1;

        % Genetic Algorithm optimization
        gaOptions = optimoptions('ga', 'Display', 'off', 'PopulationSize', 10*length(initialParams), ...
            'MaxGenerations', 100,'FunctionTolerance',1e-9,'InitialPopulationMatrix',initialParams);

        % Genetic Algorithm optimization
        paramsGenetic = ga(@(params) norm(cHemtModel(params, X) - cMeasurements)^2, ...
            length(initialParams), [], [], [], [], lb, ub, [], gaOptions);

        % Levenberg-Marquardt options
        lmOptions = optimoptions('lsqcurvefit','Display', 'off',...
            'Algorithm','levenberg-marquardt','FunctionTolerance',1e-9);

        % Levenberg-Marquardt optimization
        estimatedParams = lsqcurvefit(cHemtModel, paramsGenetic, X, cMeasurements, [], [], lmOptions);

        % Update parameters for next iteration
        parametres = [parametres;estimatedParams];

        % Calculate R-squared value
        yMean = mean(cMeasurements);
        residuals = cMeasurements - cHemtModel(estimatedParams, X);
        SSR = sum(residuals.^2); % Sum of squared residuals
        SST = sum((cMeasurements - yMean).^2); % Total sum of squares
        rsq = 1 - SSR / SST; % R-squared calculation

        % Save results
        allParams = [allParams; estimatedParams(:)'];  % One row per iteration
        rsqValues = [rsqValues; rsq];

        % History for plotting if R² is good enough
        currentError = 1 - rsq;

        if currentError <= 1
            RsqHistory(end+1) = rsq;
            iterHistory(end+1) = iteration;

            % Update plot
            semilogy(iterHistory, 1 - RsqHistory, 'o', 'LineWidth', 0.5);
            xlabel('Iterations'); ylabel('Error (1 - R^2)');
            title('R^2 improvement over iterations');
            grid on;
            drawnow;
        end

        if rsq > rsqTarget
            disp([capaName,' : Target R² > ', sprintf('%.4f', rsqTarget), ' reached, stopping iterations on the number of sigmoids.']);
            break
        end
    end

    if rsq > rsqTarget
        break
    else
        disp([capaName, ': No model meets the R² condition (Target R² = ', sprintf('%.4f', rsqTarget), ').']);
    end

    [~, bestIdx] = max(rsqValues);
    estimatedParams = allParams(bestIdx, :);

    cPred = cHemtModel(estimatedParams, X);

    % Final plot of measured vs predicted capacitance
    figure;
    semilogy(X(:,1), cMeasurements, 'b'); % Measured data in blue
    hold on;
    semilogy(X(:,1), (cPred), 'r'); % Predicted data in red
    xlabel('V_{ds} (V)');
    xlim ('auto')
    ylim ('auto')
    ylabel('Capacitance (F)');
    legend('Measured data', 'Fitted model',Location='best');
    title(['Fitted model' ' ' capaName]);
    grid on;
    hold off;
end

% Final prediction and plot
cPred = cHemtModel(estimatedParams, X);

figure;
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);

semilogy(X(:,1), cMeasurements, 'b'); % Measured data in blue
hold on;
semilogy(X(:,1), (cPred), 'r'); % Predicted data in red
xlabel('V_{ds} (V)');
xlim ('auto')
ylim ('auto')
ylabel('Capacitance (F)');
legend('Measured data', 'Fitted model');
title(['Fitted model' ' ' capaName]);
grid on;

% Display R² on the plot
xPosition = min(vds) + 0.1*(max(vds) - min(vds));
yPosition = max(cMeasurements);
txt = sprintf('R^2 = %.4f', rsq);  % Format with 4 decimals
text(xPosition, yPosition, txt, 'FontSize', 12, 'Color', 'k');
hold off;

% Save plots
saveas(gcf, fullfile(path, strcat(string(componentName),'_model'), strcat(capaName, ".pdf")));
saveas(gcf, fullfile(path, strcat(string(componentName),'_model'), strcat(capaName, ".png")));
end

function [cHemtModel, initParams, lb, ub , rsqTarget, capaName, qFunction] = adaptativeHemtModel(cMin, cMax, vMin, vMax, iModel,iCapa)

%=========================================================================
% adaptativeHemtModel - Generate sigmoid-based capacitance model for HEMT
%
% This function builds a parametric model of capacitance (Cgd, Cgs, or Cds)
% using a sum of sigmoid functions. It also computes the symbolic integral
% of the model (Q(Vds)) for use in LTSpice.
%
% INPUTS:
%   cMin, cMax   - Minimum and maximum capacitance values
%   vMin, vMax   - Minimum and maximum Vds values
%   iModel       - Number of sigmoid terms to include in the model
%   iCapa        - Index of the capacitance type (1 = Cgd, 2 = Cgs, 3 = Cds)
%
% OUTPUTS:
%   cHemtModel   - Anonymous function representing the capacitance model
%   initParams   - Initial parameter guesses
%   lb, ub       - Lower and upper bounds for parameters
%   rsqTarget    - Target R² value for model fitting
%   capaName     - Name of the capacitance being modeled
%   qFunction    - Symbolic expression of Q(Vds) for LTSpice
%=========================================================================

% Choose capacitance name and R² target based on index
switch iCapa
    case 1, capaName = 'cgd';
        rsqTarget = 0.95;
    case 2, capaName = 'cgs';
        rsqTarget = 0.75;
    case 3, capaName = 'cds';
        rsqTarget = 0.97;
    otherwise, capaName = 'Cunknown';
end

% Create parameter names with suffix
suffix = capaName;
totalParams = 1 + 3*iModel;
paramNames = cell(1, totalParams);
paramNames{1} = ['m1' suffix ' = offset'];
for k = 1:iModel
    base = 1 + (k-1)*3;
    paramNames{base+1} = sprintf('m%d%s = ', base+1, suffix);
    paramNames{base+2} = sprintf('m%d%s = ', base+2, suffix);
    paramNames{base+3} = sprintf('m%d%s = ', base+3, suffix);
end

% Build model expression as a sum of sigmoid terms
expr = 'params(1)';  % offset
for k = 0:iModel-1
    base = 2 + k*3;
    A = sprintf('params(%d)', base);
    B = sprintf('params(%d)', base+1);
    C = sprintf('params(%d)', base+2);
    sigmoid = sprintf('%s * (1 - 1./(1 + exp(-(X(:,1) - %s)/%s)))', A, B, C);
    expr = [expr, ' + ', sigmoid];
end

% Create anonymous function for capacitance model
cHemtModel = eval(['@(params, X) ' expr ';']);

% Define bounds and initial parameters
totalParams = 1 + 3*iModel;
lb = zeros(1, totalParams);
ub = zeros(1, totalParams);

lb(1) = cMin;  ub(1) = cMax;
for k = 1:iModel
    idx = 1 + (k-1)*3;
    lb(idx+1) = cMin;  lb(idx+2) = vMin;  lb(idx+3) = vMin;
    ub(idx+1) = cMax;  ub(idx+2) = vMax;  ub(idx+3) = vMax;
end
initParams = (lb+ub)/2; % Midpoint initialization

syms VDS real
% Build symbolic expression for C(VDS)
symParams = sym('m', [1 totalParams]);
for n = 1:totalParams
    symParams(n) = sym(sprintf('m%d%s', n, suffix));
end

% Symbolic integration to compute Q(Vds)
cSym = symParams(1); % offset
for k = 0:iModel-1
    base = 2 + k*3;
    A = symParams(base);
    B = symParams(base+1);
    Cparam = symParams(base+2);
    term = A * (1 - 1/(1 + exp(-(VDS - B)/Cparam)));
    cSym = cSym + term;
end

% Compute symbolic integral Q(VDS)
qFunction_sym = simplify(int(cSym, VDS));
qFunction_sym = factor(qFunction_sym);
qFunction_str = char(qFunction_sym);              
qFunction = strrep(qFunction_str, 'VDS', 'v(drain_in,source_in)');

end