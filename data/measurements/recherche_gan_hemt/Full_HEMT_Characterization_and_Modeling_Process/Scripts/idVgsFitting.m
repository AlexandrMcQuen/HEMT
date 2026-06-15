function [params, vth, b, hemtModel, idsVgsPred, Rsq] = idVgsFitting(ids, vds, vgs, path, componentName, lambda)
% IDVGSFITTING  GALM (Genetic Algorithm + Levenberg-Marquardt) fit for Id(Vgs) of HEMTs
%
% Model:
%   Id(Vgs) = I0 + A * softplus((Vgs - Vth) / B)^m
%
% Parameters (returned in 'params' in the following order):
%   params = [A, Vth, B, I0, m]
%
% Inputs:
%   ids           - Measured drain current vector [A]
%   vds           - Drain-source voltage vector [V] (not used here; kept for compatibility)
%   vgs           - Gate-source voltage vector [V]
%   path          - Output directory (string/char) where figures will be saved
%   componentName - Name/label of the device/component (string/char)
%   lambda        - (Optional) weight in [0..1] for the log-loss term in the hybrid residual
%                   (default = 0.5). The linear term gets weight (1 - lambda).
%
% Outputs:
%   params     - Fitted model parameters [A, Vth, B, I0, m]
%   vth        - Extracted threshold voltage (Vth)
%   b          - Extracted transition/smoothing parameter (B)
%   hemtModel  - Function handle: @(p, X) predicts Id from [Vds, Vgs] using parameters p
%   idsVgsPred - Fitted current values at the provided Vgs (same size as 'ids')
%   Rsq        - R-squared on linear scale between 'ids' and 'idsVgsPred'
%
% Notes:
%   - The fitting minimizes a hybrid residual mixing logarithmic and linear errors,
%     which stabilizes the fit over several decades of current while keeping linear-scale fidelity.
%   - Requires Global Optimization Toolbox (ga) and Optimization Toolbox (lsqnonlin).
%   - Helper functions 'softplus_stable', 'sigmoid', 'inv_softplus', 'inv_sigmoid'
%     must be available on the MATLAB path.
%
% Author: Salim DAHMANI / Laboratoire Ampère)
% -------------------------------------------------------------------------

if isempty(lambda)
    lambda = 0.5;  % If lambda is not provided, default to 0.5 ...
    % (equal weighting between log-scale and linear-scale residuals)
end

% ---------- Data preprocessing ----------
ids = ids(:); vgs = vgs(:); vds = vds(:); %#ok<NASGU>
epsA = 1e-15;                          % numerical floor to avoid log(0)
idsClipped = max(ids, epsA);           % clip currents for stability in log-domain
scaleLin = max(idsClipped);            % scale for the linear residual

% ---------- Model definition ----------
softplus = @(z) softplus_stable(z);
predictId = @(p, VGS) max(p(4) + p(1) .* (softplus((VGS - p(2))./p(3))).^p(5), epsA);

% Hybrid residual (log + linear): vector form (for LM) and scalar sum-of-squares (for GA)
wLog = sqrt(lambda);
wLin = sqrt(1 - lambda);
residual_vec = @(p) [ wLog * ( log(predictId(p, vgs)) - log(idsClipped) ); ...
                      wLin * ( (predictId(p, vgs) - idsClipped) / scaleLin ) ];
loss_scalar  = @(p) sum(residual_vec(p).^2);

% ---------- Physical bounds for GA ----------
% (wider bounds to allow exploring very smooth transitions)
lb = [0,   min(vgs),  0.1,  0,     0.6];
ub = [10,  max(vgs),  3.0,  1e-6,  4.0];

% ---------- Initial guess (for LM only; GA is global and does not need it) ----------
A0  = max(idsClipped) - min(idsClipped); A0 = max(A0, 1e-9);
I00 = min(idsClipped);

% Vth0: Vgs corresponding to a small current slightly above I0
target = min(I00 + 1e-6*A0, max(idsClipped));
[~, idx] = min(abs(idsClipped - target)); Vth0 = vgs(idx);

m0  = 1.2;

% Estimate B0 from the low-current log-slope (robust)
maskLow = (idsClipped <= 0.02*max(idsClipped)) & (idsClipped > epsA);
if nnz(maskLow) >= 3
    pf = polyfit(vgs(maskLow), log(idsClipped(maskLow)), 1);
    slope = max(pf(1), 1e-6);
else
    slope = 5; % fallback
end
B0 = min(max(m0/slope, 0.1), 2.0);
p0 = [A0, Vth0, B0, I00, m0];

% ---------- Stage 1: GA (global) minimizes the scalar loss ----------
gaOpts = optimoptions('ga', ...
    'Display','iter', ...
    'PopulationSize', 120, ...
    'MaxGenerations', 180, ...
    'FunctionTolerance', 1e-6, ...
    'UseParallel', false, ...     % set true if you have Parallel Computing Toolbox
    'UseVectorized', false);

nvars = numel(p0);
[pGA, fvalGA] = ga(@(p) loss_scalar(p), nvars, [], [], [], [], lb, ub, [], gaOpts); %#ok<ASGLU>

% ---------- Stage 2: LM (local) on unbounded variables ----------
% Unbounded reparametrization u -> p:
%   A  = exp(u1),                      ensures A > 0
%   Vth = u2,                          unbounded
%   B  = 5e-3 + softplus(u3),          ensures B > ~0
%   I0 = exp(u4),                      ensures I0 > 0
%   m  = mmin + (mmax-mmin)*sigmoid(u5) confines m in [mmin, mmax]
mmin = 0.6; mmax = 4.0;
toParams = @(u) [ exp(u(1)), ...
                  u(2), ...
                  5e-3 + softplus(u(3)), ...
                  exp(u(4)), ...
                  mmin + (mmax - mmin) * sigmoid(u(5)) ];

% Residual for LM in u-space:
resid_u = @(u) residual_vec(toParams(u));

% Inverse mapping p -> u (for initializing LM from GA result)
fromParams = @(p) [ log(max(p(1),1e-12)); ...
                    p(2); ...
                    inv_softplus(max(p(3)-5e-3,1e-12)); ...
                    log(max(p(4),1e-18)); ...
                    inv_sigmoid( (p(5)-mmin)/max(mmax-mmin,1e-12) ) ];

u0 = fromParams(pGA);

lmOpts = optimoptions('lsqnonlin', ...
    'Algorithm','levenberg-marquardt', ...   % LM, unbounded
    'Display','iter', ...
    'FunctionTolerance',1e-12, ...
    'StepTolerance',1e-12, ...
    'MaxIterations', 1000);

lb_u = fromParams(lb);
ub_u = fromParams(ub);

u_star = lsqnonlin(@(u) resid_u(u), u0, lb_u, ub_u, lmOpts);
params = toParams(u_star);

% ---------- Predictions & metrics ----------
idsVgsPred = predictId(params, vgs);

Rsq_lin = 1 - sum((ids - idsVgsPred).^2) / sum((ids - mean(ids)).^2);
yL     = log(idsClipped);
yLhat  = log(max(idsVgsPred, epsA));
Rsq_log = 1 - sum((yL - yLhat).^2) / sum((yL - mean(yL)).^2);
RMSE_lin = sqrt(mean((ids - idsVgsPred).^2));
RMSE_dec = sqrt(mean((log10(idsClipped) - log10(max(idsVgsPred, epsA))).^2));

metrics = struct('Rsq_lin',Rsq_lin,'Rsq_log',Rsq_log,'RMSE_lin',RMSE_lin,'RMSE_dec',RMSE_dec, ...
                 'lambda',lambda,'pGA',pGA); %#ok<NASGU>

Rsq = Rsq_lin;

% ====== Formatted parameter/matrix text for plot annotations ======
paramText = sprintf([ ...
    'Estimated parameters:\n', ...
    'A = %.3e\n', ...
    'V_{th} = %.4f V\n', ...
    'B = %.4f V\n', ...
    'I_{0} = %.3e A\n', ...
    'm = %.3f\n', ...
    'R^2 = %.4f\n'], ...
    params(1), params(2), params(3), params(4), params(5), Rsq);

% ---------- Linear-scale plot ----------
figure('Name', sprintf('%s - Linear scale (GALM)', string(componentName)));
% Set figure size for saving
set(gcf, 'PaperPosition', [0 0 15 10]);  % [left, bottom, width, height]
set(gcf, 'PaperSize', [15 10]);          % Paper dimensions

scatter(vgs, ids, 14, 'b','filled'); hold on;
scatter(vgs, idsVgsPred, 14, 'r','filled');
xlabel('V_{gs} (V)');
ylabel('I_{d} (A)');
grid on;
legend('Measured','Model','Location','best');
title('');

% Legend at top
legend('Measured','Model','Location','north');

% Parameter box: Times New Roman, transparent background & border
ax = gca;
text(ax, 0.05, 0.90, paramText, ...
    'Units', 'normalized', ...
    'Interpreter', 'tex', ...        % for V_{th}, R^2, etc.
    'HorizontalAlignment', 'left', ...
    'VerticalAlignment', 'top', ...
    'FontName', 'Times New Roman', ...
    'FontSize', 12, ...
    'Color', [0 0 0], ...
    'BackgroundColor', 'none', ...
    'Margin', 8, ...
    'EdgeColor', 'none');

ylim([0, min(max(ids), max(idsVgsPred))]);

saveas(gcf, strcat(path, '\', string(componentName),'_model\ Ids(Vgs) fitted model lin', ".pdf"));
saveas(gcf, strcat(path, '\', string(componentName),'_model\ Ids(Vgs) fitted model lin', ".png"));

% ---------- Semilog plot ----------
figure('Name', sprintf('%s - Semilog (GALM)', string(componentName)));
% Set figure size for saving
set(gcf, 'PaperPosition', [0 0 15 10]);  % [left, bottom, width, height]
set(gcf, 'PaperSize', [15 10]);          % Paper dimensions

semilogy(vgs, abs(ids), 'bo','MarkerFaceColor','b','MarkerSize',4,'LineWidth',1.0); 
hold on;
semilogy(vgs, idsVgsPred, 'ro','MarkerFaceColor','r','MarkerSize',4,'LineWidth',1.0);
xlabel('V_{gs} (V)');
ylabel('I_{d} (A)');
grid on;
title('');
legend('Measured','Model','Location','southeast');

ax = gca;
text(ax, 0.02, 0.98, paramText, ...
    'Units', 'normalized', ...
    'Interpreter', 'tex', ...
    'HorizontalAlignment', 'left', ...
    'VerticalAlignment', 'top', ...
    'FontName', 'Times New Roman', ...
    'FontSize', 12, ...
    'Color', [0 0 0], ...
    'BackgroundColor', 'none', ...
    'Margin', 8, ...
    'EdgeColor', 'none');

saveas(gcf, strcat(path, '\', string(componentName),'_model\ Ids(Vgs) fitted model log', ".pdf"));
saveas(gcf, strcat(path, '\', string(componentName),'_model\ Ids(Vgs) fitted model log', ".png"));

% Model handle + convenience outputs
hemtModel = @(p, X) max(p(4) + p(1) .* (softplus((X(:,2) - p(2))./p(3))).^p(5), epsA);
vth = params(2);
b   = params(3);
end

% ===== Helpers =====
function y = softplus_stable(z)
    % Stable softplus: log(1+exp(z)), avoids overflow for large |z|
    y = zeros(size(z));
    pos = z > 50; neg = z < -50; mid = ~(pos | neg);
    y(pos) = z(pos);                % z >> 0 → softplus ≈ z
    y(neg) = exp(z(neg));           % z << 0 → softplus ≈ exp(z)
    y(mid) = log1p(exp(z(mid)));    % safe zone
end

function s = sigmoid(x), s = 1./(1+exp(-x)); end   % Logistic map R→(0,1)
function x = inv_sigmoid(s), s = min(max(s,1e-12),1-1e-12); x = log(s./(1-s)); end

function x = inv_softplus(y)
    % Approx inverse of softplus for initialization
    y = max(y, 1e-12);
    ey = exp(y) - 1;
    x = y; small = ey > 0 & ey < 1e6;
    x(small) = log(ey(small));
end