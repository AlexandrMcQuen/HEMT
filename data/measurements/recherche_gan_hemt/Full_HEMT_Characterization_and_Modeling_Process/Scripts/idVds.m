function [idsData,vgsData,vdsData] = idVds(pathComponent, fileContinuous,filePulse,componentName)
close all

% Define input files (continuous and pulse measurements)
File = {fileContinuous , filePulse};

% Color codes for different Vgs ranges
colorsPlot = {'#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30','#4DBEEE','#A2142F','#00FFFF'}; % 1-8V
colorsPlot2 = {'#00FF00','#000000','#FF00FF','#FFFF00', '#FF0000', '#0000FF'}; % Other voltages

% Axis labels and default Y-axis limits
y1 = 'I_{d} (A)';
y2 = 'I_{g} (A)';

% Initialize output arrays
idsFull = []; % Drain current matrix
vdsFull = []; % Drain voltage matrix (corrected for Rs+Rd)
vgsFull = []; % Gate voltage matrix
igsFull = []; % Gate current matrix

% Process both measurement files
for fileType = 1:length(File)
    % Read data file
    Fichier = fullfile(pathComponent, string(File(fileType)));

    % Read entire file as text lines
    fid = fopen(Fichier, 'r');
    txt = textscan(fid, '%s', 'Delimiter', '\n');
    fclose(fid);
    txt = txt{1};  % txt est une cellule contenant toutes les lignes du fichier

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

    % Get number of points per level
    Dimension2 = 'Dimension2';
    ix = contains(txt,Dimension2);
    for i = 1:nRow
        if ix(i) == 1
            dimLine2 = i; % Line containing points per level
            break
        end
    end

    % Extract text from specific cells in the input data
    str1 = txt{dimLine};     % Line containing Vds dimension info
    str2 = txt{dimLine2};    % Line containing Vgs dimension info

    % Extract numerical values using sscanf
    % The format string skips unused values using %*f
    nVdsPoints1 = sscanf(str1, 'Dimension1, %f, %*f, %*f, %*f;;;');  % Number of Vds points
    nVgsSteps2 = sscanf(str2, 'Dimension2, %f, %*f, %*f, %*f;;;');  % Number of Vgs steps

    % Compute the total number of data points
    % "+3" accounts for header or offset lines at the beginning
    nPoints = (nVdsPoints1 * nVgsSteps2) + 3;

    % Extract the relevant portion of the raw data
    idsVdsData = txt(dimLine:nRow);

    % Determine the number of columns from the first line
    firstLine = strsplit(idsVdsData{1}, ',');
    nCols = numel(firstLine);  % Number of columns in the dataset

    % Initialize a cell array to store split data
    idsVdsDataSplitted = cell(nPoints, nCols);

    % Split each line into individual values and clean up formatting
    for i = 1:nPoints
        splitted = strsplit(idsVdsData{i}, ',');

        % Remove trailing ';;;' from the last cell
        splitted{end} = strrep(splitted{end}, ';;;', '');
        splitted{end} = strtrim(splitted{end});  % Optional: remove extra spaces

        % Store the cleaned line in the cell array
        idsVdsDataSplitted(i,:) = splitted;
    end

    % Convert the cell array of strings to a numeric matrix
    idsVdsDataSplitted = str2double(idsVdsDataSplitted);


    % Set up level processing parameters
    nVgsSteps = idsVdsDataSplitted(2,2);              % Number of Vgs levels
    nVdsSteps = (idsVdsDataSplitted(1,2));            % Points per level
    start = 4; % First data row
    stop = start + nVdsSteps-1;                         % Last data row for first level
    k = 1;                                              % Initialize column index

    % Process each Vgs level
    for i = 1:nVgsSteps
        if i == nVgsSteps
            stop = length(idsVdsDataSplitted); % Adjust for last level
        end

        % Extract and correct measurements for current level
        for j = start:stop
            ids(i,k) = idsVdsDataSplitted(j,iIds); % Raw drain current
            vds(i,k) = idsVdsDataSplitted(j,iVds); % Corrected Vds
            vgs(i,k) = idsVdsDataSplitted(j,iVgs); % Gate voltage
            igs(i,k) = idsVdsDataSplitted(j,iIgs); % Gate current
            k = k+1;
        end
        start = start + nVdsSteps; % Move to next level
        stop = stop + nVdsSteps;
        k = 1; % Reset column index
    end

    % Aggregate data from both files
    idsFull = [idsFull;ids];
    vdsFull = [vdsFull;vds];
    vgsFull = [vgsFull;vgs];
    igsFull = [igsFull;igs];

    clear idsVdsDataSplitted % Free memory
end

% Plot Ids-Vds characteristics
j = 1; % Color index for normal Vgs range
k = 1; % Color index for other Vgs values

[R, ~] = size(idsFull);

% Initialize cell arrays to store rows with variable lengths
vdsCells = cell(R, 1);
idsCells = cell(R, 1);
vgsCells = cell(R, 1);
maxLength = 0;

for i = 1:R
    iValid = vdsFull(i,:) <= 5;  % index des Vds valides

    vdsRow = vdsFull(i, iValid);
    idsRow = idsFull(i, iValid);
    vgsRow = vgsFull(i, iValid);

    vdsCells{i} = vdsRow;
    idsCells{i} = idsRow;
    vgsCells{i} = vgsRow;

    % Refresh maximum size of columns
    maxLength = max(maxLength, length(vdsRow));
end

% Création des matrices finales remplies de NaN
vdsData = NaN(R, maxLength);
idsData = NaN(R, maxLength);
vgsData = NaN(R, maxLength);

% Remplissage des matrices avec padding NaN
for i = 1:R
    len = length(vdsCells{i});
    vdsData(i, 1:len) = vdsCells{i};
    idsData(i, 1:len) = idsCells{i};
    vgsData(i, 1:len) = vgsCells{i};
end


figure(1)
set(gcf, 'Position', [100, 100, 750, 500]) % Set figure size
set(gcf, 'PaperPosition', [0 0 15 10]); % Set print dimensions
set(gcf, 'PaperSize', [15 10]); % Set paper size

% Plot each I-V curve
for i = 1:R
    % Select color based on Vgs range
    if round(vgsFull(i,1))>0 && round(vgsFull(i,1))<=8
        color = colorsPlot{j};
        j = j+1;
    else
        color = colorsPlot2{k};
        k = k+1;
    end

    % Plot corrected I-V characteristics
    plot(vdsData(i,:),idsData(i,:),'-','Color',color,'LineWidth',2);
    hold on
    grid on
    vgsLegends(i,1) = string(round(vgsFull(i,1))); % Legend entries
    xlim([0,max(max(vdsData))]); % Fixed X-axis range
end

% Format Ids-Vds plot
xlabel('V_{ds}  (V)')
title('')
ylabel(y1)
Unite = ' V';
Vgs = 'V_{gs}  = ';
vgsLegends = strcat(Vgs,vgsLegends,Unite);
legend(vgsLegends,'Location','northwest');
componentName = strtrim(componentName);

% Plot Igs-Vds characteristics
j = 1;
k = 1;
figure(2)
for i = 1:R
    % Color selection
    if round(vgsFull(i,1))>0 && round(vgsFull(i,1))<=8
        color = colorsPlot{j};
        j = j+1;
    else
        color = colorsPlot2{k};
        k = k+1;
    end

    % Plot gate current
    plot(vdsFull(i,:),igsFull(i,:),'-','Color',color,'LineWidth',1.5);
    hold on
    grid on
    xlim([0,max(max(vdsData))]);
end

% Format Igs plot
xlabel('V_{ds} (V)')
ylabel(y2)
title('')
legend(vgsLegends,'Location','northeast');

% Save Igs plots
figure(2)
set(gcf, 'Position', [100, 100, 750, 500])
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot full Igs(Vds).png'))
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot full Igs(Vds).pdf'))

% Save Ids plots with timestamp
figure(1)
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot full Ids(Vds).png'))
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot full Ids(Vds).pdf'))
end