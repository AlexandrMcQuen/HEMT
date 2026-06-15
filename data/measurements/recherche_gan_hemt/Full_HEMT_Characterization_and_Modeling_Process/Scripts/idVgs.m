function [idsTransferCharacteristics,vgsTransferCharacteristics,vdsTransferCharacteristics] = idVgs(pathComponent, fileContinuous, filePulse, componentName)

% [idsTransferCharacteristics, vgsTransferCharacteristics, vdsTransferCharacteristics]

% Description:
%   This script processes Ciss, Coss, and Crss measurements for power electronic
% Key Steps:
%   1. INITIALIZATION SECTION
%   2. DATA PROCESSING SECTION
%   3. DATA COMBINATION SECTION
%   4. PLOTTING SECTION
%   5. FIGURE SAVING SECTION
% Author: [Salim DAHMANI]
% Last Updated: [24/06/2025]

% =========================================================================
%% INITIALIZATION SECTION

% Store input filenames Continuous & Pulsed measurement data file
File = {fileContinuous, filePulse}; % Cell array for batch processing
nFile = length(File);               % Number of files to process

colorPlots = {'#77AC30','#4DBEEE','#A2142F','#7E2F8E'};

% Plot configuration parameters
y1 = 'I_{d} (A)';            % Left y-axis label
y2 = 'I_{gs} (A)';            % Right y-axis label

% Initialize data storage vectors
idsCont = [];  % Continuous drain current
vgsCont = [];  % Continuous gate voltage
igsCont = [];  % Continuous gate current
vdsCont = [];  % Continuous drain voltage

idsPulse = [];    % Pulsed drain current
vgsPulse = [];    % Pulsed gate voltage
igsPulse = [];    % Pulsed gate current
vdsPulse = [];    % Pulsed drain voltage

% =========================================================================
%% DATA PROCESSING SECTION
% =========================================================================

% Process both continuous and pulsed measurement files


for iFile = 1:nFile
    % Construct full file path
    Fichier = fullfile(pathComponent, string(File(iFile)));   
    
    % Read entire file as text lines
    fid = fopen(Fichier, 'r');
    txt = textscan(fid, '%s', 'Delimiter', '\n');
    fclose(fid);
    txt = txt{1};  % Data in a cell

    headerRow = [];
    for k = 1:numel(txt)
        parts = strsplit(txt{k}, {'\t',' ',',',';'});
        parts = parts(~cellfun('isempty', parts)); % Delete all the voids
        if ~isempty(parts) && strcmp(parts{1}, 'DataName')
            headerRow = parts;
            break;
        end
    end
    % Identify the idx
    iIds = find(strcmp(headerRow, 'Ids'));
    iVds = find(strcmp(headerRow, 'Vds'));
    iIgs = find(strcmp(headerRow, 'Igs'));
    iVgs = find(strcmp(headerRow, 'Vgs'));

    % Locate the start of numerical data section
    nRow = size(txt, 1);  % Get number of rows in txt

    % Find measurement dimension information
    Dimension1 = 'Dimension1';
    ix = contains(txt,Dimension1);
    for i = 1:nRow
        if ix(i) == 1
            dimLine = i;  % Store line with dimension info
            break
        end
    end

    % Find number of measurement steps
    k = 1;

    % Extract numerical data section
    idsVdsData = txt(dimLine:nRow);
    firstLine = strsplit(idsVdsData{1}, ',');
    nCols = numel(firstLine);                          % Number of columns
    nRows = length(idsVdsData);                      % Number of rows

    idsVdsDataSplited = cell(nRows,nCols);

    % Split comma-separated values and convert to numbers
    for i = 1:length(idsVdsData)
        idsVdsDataSplited(i,:) = strsplit(idsVdsData{i},',');
    end
    idsVdsDataSplited = str2double(idsVdsDataSplited);

    % Get measurement parameters
    nVgsSteps = idsVdsDataSplited(2,2);      % Number of Vgs steps
    steps = (idsVdsDataSplited(1,2));        % Points per Vgs step
    start = 4;                                  % First data row index
    stop = start + steps-1;                     % Last data row index

    % Process each Vgs level separately
    for i = 1:nVgsSteps
        % Extract data for current Vgs level
        for j = start:stop
            ids(i,k) = idsVdsDataSplited(j,iIds);  % Drain current
            vds(i,k) = idsVdsDataSplited(j,iVds);   % Drain voltage
            vgs(i,k) = idsVdsDataSplited(j,iVgs);   % Gate voltage
            igs(i,k) = idsVdsDataSplited(j,iIgs);   % Gate current
            k = k+1;
        end
        % Move to next Vgs level
        start = start + steps;
        stop = stop + steps;
        k = 1;  % Reset column index
    end

    % Generate preliminary plot of raw data
    for i = 1:1
        figure(i)
        % Left axis: Ids vs Vgs (log scale)
        semilogy(vgs(i,:),abs(ids(i,:)),'-','LineWidth', 2,'Color',colorPlots{iFile});
        grid on
        xlabel('V_{gs} (V)')
        ylabel('I_{d} (A)')
        xlim('auto')  % Standard voltage range for power devices
        legendes(i,1) = string(round(vds(i,1))); %#ok<*AGROW>
        hold on
    end

    clear idsVdsDataSplited

    % Store processed data based on measurement type
    if iFile == 1
        % Continuous measurement data
        idsCont = [idsCont,ids];
        vgsCont = [vgsCont,vgs];
        igsCont = [igsCont,igs];
        vdsCont = [vdsCont,vds];
    elseif iFile == 2
        % Pulsed measurement data
        idsPulse = [idsPulse,ids];
        vgsPulse = [vgsPulse,vgs];
        igsPulse = [igsPulse,igs];
        vdsPulse = [vdsPulse,vds];
    end
end

% =========================================================================
%% DATA COMBINATION SECTION
% =========================================================================

% Define the Vgs range for the search based on the component type
if strcmp(componentName, 'TLN2')

    vgsMin = -1;    % Lower bound of Vgs for TLN2 component
    vgsMax = 1;     % Upper bound of Vgs for TLN2 component
else
    vgsMin = 1.15;  % Lower bound of Vgs for SMD components
    vgsMax = 1.5;   % Upper bound of Vgs for SMD components
end

% Find the indices of Vgs values that fall within the defined range
validIdx = find(vgs >= vgsMin & vgs <= vgsMax);

% Compute the absolute difference between pulsed and continuous Id values
diffCurrent = abs(idsPulse - idsCont);

% Focus only on the differences within the valid Vgs range
diffValid = abs(idsCont(validIdx) - idsPulse(validIdx));

% Find the index of the minimum difference within the valid range
[~, localMinIdx] = min(diffValid);

% Convert the local index to the global index in the full dataset
Index = validIdx(localMinIdx);

% Merge the continuous and pulsed curves at the optimal transition point
% This creates a smooth transfer characteristic by combining the most accurate parts of each measurement
idsTransferCharacteristics = [idsCont(1:Index), idsPulse(Index+1:end)];
vgsTransferCharacteristics = [vgsCont(1:Index), vgsPulse(Index+1:end)];
vdsTransferCharacteristics = [vdsCont(1:Index), vdsPulse(Index+1:end)];

% =========================================================================
%% PLOTTING SECTION
% =========================================================================

figure (1)
semilogy(vgsTransferCharacteristics, abs(diffCurrent), '-', 'LineWidth', 2,'Color',colorPlots{3});
xlim([min(vgsTransferCharacteristics), max(vgsTransferCharacteristics)])  % Standard voltage range
legend('I_{Continuous mode}','I_{Pulse mode}','abs(I_{Pulse}-I_{Cont})', 'Location','northwest')

% Figure 2: Combined Ids and Igs characteristics
figure(2)
clf;  % Clear previous figure

% Left axis: Combined Ids vs Vgs
yyaxis left
semilogy(vgsTransferCharacteristics, abs(idsTransferCharacteristics), ':', 'LineWidth', 2)
xlabel('V_{gs} (V)')
ylabel('I_{d} (A)')
hold on

% Right axis: Gate current
yyaxis right
semilogy(vgsTransferCharacteristics, abs(igs(1,:)), '-', 'LineWidth', 2);
ylabel(y2)
grid on
xlim('auto')  % Standard voltage range
legend('I_{d}','I_{gs}', 'Location','northwest')

% Ensure logarithmic scale for right axis
ax = gca;
ax.YScale = 'log';

% Create comprehensive title with device parameters
titre = strcat('Ids-Vgs - ',componentName,'- V_{ds} =', num2str(round(vdsPulse(1))),'V');
title(titre)

% Figure 3: Normalized current characteristics
figure(3)
% Left axis: Absolute current
semilogy(vgsTransferCharacteristics, abs(idsTransferCharacteristics), '-', 'LineWidth', 2,'Color',colorPlots{4})
xlabel('V_{gs} (V)')
grid on

ylabel(y1)
ylim('auto')  % Use width-dependent limits
xlim('auto')

% =========================================================================
%% FIGURE SAVING SECTION
% =========================================================================

% Save Figure 1 (Initial raw data plot)
figure(1)
set(gcf, 'PaperPosition', [0 0 15 10]);  % Set paper size
set(gcf, 'PaperSize', [15 10]);          % Set output dimensions
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot concat Ids(Vgs).png'))
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot concat Ids(Vgs).pdf'))
hold off

% Save Figure 2 (Combined characteristics)
figure(2)
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot concat Ids&Igs(Vgs).png'))
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot concat Ids&Igs(Vgs).pdf'))
hold off

% Save Figure 3 (Normalized current plot)
figure(3)
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot full Ids(Vgs).png'))
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot full Ids(Vgs).pdf'))
hold off

% Additional linear-scale plot
figure
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);
plot(vgsTransferCharacteristics, abs(idsTransferCharacteristics), '-', 'LineWidth', 2)
xlabel('V_{gs} (V)')
ylabel('I_{d} (A)')
legend(strcat('V_{ds} = ',num2str(round(vdsTransferCharacteristics(end))),'V'))  % Default Vds value
grid on
xlim('auto')
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot full Ids(Vgs) linear.pdf'))
end