% Clear workspace, close figures, and clear command window
clear all
close all
clc
tic
maxIterIV = 100; % Set maximum iterations for IV
maxIterCV = 100; % Set maximum iterations for CV

% Get the folder where the script is located
scriptFolder = fileparts(mfilename('fullpath'));

% Go up one level to find 'data' next to the script folder
dataFolder = fullfile(scriptFolder, '..', 'data');
dataFolder = char(java.io.File(dataFolder).getCanonicalPath()); % resolve '..'

% List all items in 'data'
d = dir(dataFolder);

% Filter only real subfolders (exclude '.' and '..')
isSubFolder = [d.isdir] & ~ismember({d.name}, {'.','..'});
componentOptions = {d(isSubFolder).name};

% Check if any folder was found
if isempty(componentOptions)
    error('No subfolders found in the "data" folder.');
end

% Ask the user to select the component reference
[selectionIdx, ok] = listdlg('PromptString', 'Select the component reference:', ...
                             'SelectionMode', 'single', ...
                             'ListString', componentOptions);

if ~ok
    error('No component selected. Script aborted.');
end

% Assign the selected component
componentReference = componentOptions{selectionIdx};
fprintf('Component selected: %s\n', componentReference);

% Start timer
tic

% Get the full path of the current script
currentFile = mfilename('fullpath');
[currentPath, ~, ~] = fileparts(currentFile);

% Go up one level to access the main folder
parentPath = fileparts(currentPath);

% Build the path to the Data folder
path = fullfile(parentPath, 'Data');

% Build the path to the specific component folder
componentPath = fullfile(path, componentReference);

% Ensure componentReference is treated as a string (in case it's not already)
componentReference = string(componentReference);

% Construire le chemin complet du nouveau dossier
newFolderPath1 = fullfile(componentPath, strcat(string(componentReference),'_plots'));
newFolderPath2 = fullfile(componentPath, strcat(string(componentReference),'_model'));
newFolderPath3 = fullfile(componentPath, strcat(string(componentReference),'_library'));

% Créer le dossier
mkdir(newFolderPath1);
mkdir(newFolderPath2);
mkdir(newFolderPath3);

% Initialize arrays for transfer characteristics data
idsTransferCharacteristics = [];
vdsTransferCharacteristics = [];
vgsTransferCharacteristics = [];

% Initialize arrays for output characteristics data
idsOutputCharacteristics = [];
vdsOutputCharacteristics = [];
vgsOutputCharacteristics = [];

% Initialize arrays for inverse characteristics data
idsReverseCharacteristics = [];
vdsReverseCharacteristics = [];
vgsReverseCharacteristics = [];

% File indice current measurements
iFile = 1;

% Number of components to process
nComponents = length(componentReference);

% Loop through each component group
for j = 1:nComponents

    % Get measurement filenames for current Component_reference
    [fileOcCont, fileOcPulse, fileTcCont, fileTcPulse, fileOciPulse,~,~,~]...
        = filesNames(componentPath, componentReference,iFile);

    % Extract transfer characteristics data
    [idsTransferCharacteristics, vgsTransferCharacteristics, vdsTransferCharacteristics]...
        = idVgs(componentPath, fileTcCont, fileTcPulse,componentReference);

    % Extract output characteristics data
    [idsOutputCharacteristics, vgsOutputCharacteristics, vdsOutputCharacteristics]...
        = idVds(componentPath, fileOcCont, fileOcPulse,componentReference);

    % Extract inverse characteristics data
    [idsReverseCharacteristics, vgsReverseCharacteristics, vsdOutputCharacteristics]...
        = idVsd(componentPath, fileOciPulse,componentReference);
end

close all

% Fit transfer characteristics model
[paramsTC, vth, b, hemtModelTC, idsVgsPred, rsqTC] = ...
    idVgsFitting(idsTransferCharacteristics, vdsTransferCharacteristics, vgsTransferCharacteristics, componentPath, componentReference,0.5);

% Fit output characteristics model
[paramsOC, idsPredOC, ~, rsqOC, hemtModelOC] = ...
    idVdsFitting(idsOutputCharacteristics, vdsOutputCharacteristics, vgsOutputCharacteristics, vth, b, componentPath,componentReference,maxIterIV);

% Fit inverse characteristics model
[paramsRC, idsPredRC, rsqRC, hemtModelRC] = ...
    idVsdFitting(idsReverseCharacteristics, vsdOutputCharacteristics, vgsReverseCharacteristics, componentPath,componentReference,maxIterIV);
hold off

% Display R-squared values
disp(['Rsq_TC : ', num2str(rsqTC)]);
disp(['Rsq_OC : ', num2str(rsqOC)]);
disp(['Rsq_OCI : ', num2str(rsqRC)]);

%% Capacitances model
iFile = iFile+1; % File indice capacitances measurements

couleursPlot = {"#0072BD","#D95319","#77AC30"}; % Blue, Orange, Green

[~, ~, ~, ~, ~,fileCiss,fileCoss,fileCrss] = ...
    filesNames(componentPath, componentReference,iFile);

[crss, vds1] = cVds(componentPath, fileCrss); % Crss-Vds data extraction
[ciss, vds2] = cVds(componentPath, fileCiss); % Ciss-Vds data extraction
[coss, vds3] = cVds(componentPath, fileCoss); % Coss-Vds data extraction

% Compute derived capacitances:
cgd = crss;          % Gate-Drain capacitance
cds = coss - crss;   % Drain-Source capacitance
cgs = ciss - crss;   % Gate-Source capacitance
meanCgs = mean(cgs); % Treated as constant due to its low variation

%% 5. MODEL FITTING (Cgd, Cgs, Cds)
close all;  % Close any open figures

% Capacitance types to model
capacitance = ['cgd'; 'cgs'; 'cds'];

% Initialize arrays:
rsq = zeros(1, height(capacitance));          % Stores max Rsq for each fit
rsqC = repmat({0}, 1, height(capacitance));        % Cell array for all Rsq values

capaPred = zeros(height(capacitance), size(cgd, 2)); % Estimated parameters initialization

paramsEstimesCapa = repmat({0}, 1, height(capacitance)); % Model parameters
QSimplified = repmat({0}, 1, height(capacitance));

for i = 1:height(capacitance)
    % Fit models to Cgd, Cgs and Cds
    [paramsEstimesCapa{i}, rsqC{1,i}, capaPred(i,:),QSimplified{i}] = ...
        capacitancesFitting(componentPath, vds1, eval(capacitance(i,:)),i ,componentReference,maxIterCV);
    rsq(i) = max(rsqC{1,i });
end

% Extract predicted values
crssPred = capaPred(1,:);  % Crss model
cissPred = capaPred(2,:) + capaPred(1,:);  % Ciss model
cossPred = capaPred(3,:) + capaPred(1,:);  % Coss model

% Create figure
figure(6);
set(gcf, 'Position', [100, 100, 750, 500]);  % [x,y,width,height]

% Plot MODELED & MEASURED values

semilogy(vds3, cossPred, 'color', [0.5, 0.5, 1], 'Marker', '*', ...
    'LineWidth', 0.5, 'DisplayName', 'Coss Model');
hold on;
semilogy(vds1, cissPred, 'color', [0.5, 1, 0.5], 'Marker', '*', ...
    'LineWidth', 0.5, 'DisplayName', 'Ciss Model');
semilogy(vds2, crssPred, 'color', [1, 0.5, 0.5], 'Marker', '*', ...
    'LineWidth', 0.5, 'DisplayName', 'Crss Model');

% Plot MEASURED values (log scale)
semilogy(vds3(1:1:end), coss(1:1:end), 'Color', [0, 0, 0.75], ...
    'LineWidth', 2, 'DisplayName', 'Measured Coss');
semilogy(vds1(1:1:end), ciss(1:1:end), 'Color', [0, 0.5, 0], ...
    'LineWidth', 2, 'DisplayName', 'Measured Ciss');
semilogy(vds2(1:1:end), crss(1:1:end), 'Color', [0.75, 0, 0], ...
    'LineWidth', 2, 'DisplayName', 'Measured Crss');

legend('show','Location', 'east');

% Format axes
xlabel('Drain-Source Voltage, V_{ds} (V)');
xlim([min(vds1),max(vds1)]);
ylabel('Capacitance (F)');
set(gca, 'YScale', 'log');
grid on;
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);
saveas(gcf, strcat(componentPath, '\', string(componentReference),'_model\ Capacitances.pdf'));
saveas(gcf, strcat(componentPath, '\', string(componentReference),'_model\ Capacitances.png'));
saveas(gcf, fullfile(componentPath, char(string(componentReference) + "_model"), "Capacitances.pdf"));
saveas(gcf, fullfile(componentPath, char(string(componentReference) + "_model"), "Capacitances.png"));

%% Charge error calculations
% --- MODEL charges ---
Qoss_model = cumtrapz(vds3, cossPred);
Qiss_model = cumtrapz(vds1, cissPred);
Qrss_model = cumtrapz(vds2, crssPred);

% --- MEASURED charges ---
Qoss_meas = cumtrapz(vds3, coss);
Qiss_meas = cumtrapz(vds1, ciss);
Qrss_meas = cumtrapz(vds2, crss);

% -------------------------------------------------
% Relative error (final value, scalar)
% -------------------------------------------------
err_Qoss = abs(100 * (Qoss_model(end) - Qoss_meas(end)) / Qoss_meas(end));
err_Qiss = abs(100 * (Qiss_model(end) - Qiss_meas(end)) / Qiss_meas(end));
err_Qrss = abs(100 * (Qrss_model(end) - Qrss_meas(end)) / Qrss_meas(end));

% -------------------------------------------------
% Plot charges using semilogy
% -------------------------------------------------
figure('Name','Integrated Charges Comparison','NumberTitle','off');
set(gcf, 'Position', [100, 100, 750, 500]);  % [x,y,width,height]

% Q_model
semilogy(vds2, Qrss_model, '*', 'Color', [1 0.5 0.5], ...
    'LineWidth', 1.5, 'DisplayName', 'Qrss Model');
hold on
semilogy(vds1, Qiss_model, '*', 'Color', [0.5 1 0.5], ...
    'LineWidth', 1.5, 'DisplayName', 'Qiss Model');
semilogy(vds3, Qoss_model, '*', 'Color', [0.5 0.5 1], ...
    'LineWidth', 1.5, 'DisplayName', 'Qoss Model'); hold on;

% Q_measure
semilogy(vds2, Qrss_meas, '-', 'Color', [0.75 0 0], ...
    'LineWidth', 2, 'DisplayName', 'Qrss Measured'); hold on
semilogy(vds1, Qiss_meas, '-', 'Color', [0 0.5 0], ...
    'LineWidth', 2, 'DisplayName', 'Qiss Measured');
semilogy(vds3, Qoss_meas, '-', 'Color', [0 0 0.75], ...
    'LineWidth', 2, 'DisplayName', 'Qoss Measured');

y1 = ylim;
grid on;
xlabel('V_{DS} (V)');
ylabel('Charge (C)');
legend('show','Location','best');

lg = legend('show','Location', 'best');

% Format axes
xlabel('V_{ds} (V)');
xlim([0,max(vds1)]);
ylabel('Charges (C)');
set(gca, 'YScale', 'log');
grid on;
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);
% Get number of legend entries
nEntries = numel(lg.String);

% Maximum number of legend entries per column
maxPerColumn = 3;

% Compute how many columns are needed
lg.NumColumns = ceil(nEntries / maxPerColumn);
legend(Box="off")
ax = gca;
ax.FontSize = 28;

texts = findall(gcf,'Type','text');

set(texts,'FontSize',25);
set(gca, 'YScale', 'log');   % or XScale depending on your axis

%% Library generation

generateLibFile(newFolderPath3, componentReference, vth, b, paramsOC, paramsRC...
    , capacitance, paramsEstimesCapa, QSimplified, hemtModelOC, hemtModelRC, meanCgs, toc);

close all
fclose('all');

disp(['Execution time : ', num2str(toc)]);