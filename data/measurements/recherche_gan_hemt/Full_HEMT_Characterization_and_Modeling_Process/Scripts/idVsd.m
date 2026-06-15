function [isdData,vgsData,vsdData] = idVsd(pathComponent,filePulse,componentName)
close all

% Input pulse measurement file
pulseFile = [filePulse];                                               
file = {pulseFile};

% Color schemes for plotting
couleursPlot = {'#0072BD','#D95319','#EDB120','#7E2F8E','#77AC30','#4DBEEE','#A2142F','#00FFFF'};
couleursPlot2 = {'#00FF00','#000000','#FF00FF','#FFFF00', '#FF0000', '#0000FF'};

% Axis labels and limits
y1 = 'I_{d} (A)';

% Initialize output arrays
isdData = [];       % Source-drain current
vsdData = [];       % Source-drain voltage (corrected)
vgsData = [];       % Gate-source voltage
igsFull = [];       % Gate current

for typeFile = 1:length(file)
    % Read measurement file
    Fichier = fullfile(pathComponent, pulseFile);
    fid = fopen(Fichier, 'r');
    txt = textscan(fid, '%s', 'Delimiter', '\n');
    fclose(fid);
    txt = txt{1};  % txt est une cellule contenant toutes les lignes du fichier

    % Find number of measurement levels
    % Locate the start of numerical data section
    nRow = size(txt, 1);  % Get number of rows in txt

    % Find measurement dimension information
    Dimension1 = 'Dimension1';
    ix = contains(txt,Dimension1);

    for i = 1:nRow
        if ix(i) == 1
            dimLine = i;
            break
        end
    end

    % Get points per level
    k = 1;

     % Extract numerical data section
    isdVsdData = txt(dimLine:nRow);
    firstLine = strsplit(isdVsdData{1}, ',');
    nCols = numel(firstLine);                          % Number of columns
    nRows = length(isdVsdData);                      % Number of rows
    isdVsdDataSplitted = cell(nRows,nCols);

    for i = 1:nRows
        isdVsdDataSplitted(i,:) = strsplit(isdVsdData{i},',');
    end
    isdVsdDataSplitted = str2double(isdVsdDataSplitted);

    % Setup level processing
    nVgsSteps = isdVsdDataSplitted(2,2);
    nVsdSteps = (isdVsdDataSplitted(1,2));
    start = 4;
    stop = start + nVsdSteps-1;

    % Process each Vgs level
    for i = 1:nVgsSteps
        if i == nVgsSteps
            stop = length(isdVsdDataSplitted);
        end

        % Extract and correct measurements        
        for j = start:stop
            Isd(i,k) = isdVsdDataSplitted(j,2); 
            Vsd(i,k) = isdVsdDataSplitted(j,3);
            Vgs(i,k) = isdVsdDataSplitted(j,5);
            Igs(i,k) = isdVsdDataSplitted(j,4);
            k = k+1;
        end
        start = start + nVsdSteps;
        stop = stop + nVsdSteps;
        k = 1;
    end

    % Aggregate data
    isdData = [isdData;Isd];
    vsdData = [vsdData;Vsd];
    vgsData = [vgsData;Vgs];
    igsFull = [igsFull;Igs];

    clear isdVsdDataSplitted
end

% ==== Choice for Vgs ====
if contains(componentName, 'TLN2')
    valuesToKeepVgs = [-2 0 2 4 5]; % FOR TLN2
elseif strcmp(componentName, 'SGT120R65AL') || strcmp(componentName, 'GS66508B')
    valuesToKeepVgs = [-3 0 6]; % FOR STM & GS066508B
elseif strcmp(componentName, 'GS65030')
    valuesToKeepVgs = [-1 0 2]; % FOR GS65030
end

rowsToKeep = ismember(round(vgsData(:,1)), valuesToKeepVgs);
vgsData = vgsData(rowsToKeep,:);
isdData = isdData(rowsToKeep,:);
vsdData = vsdData(rowsToKeep,:);
% =================================

% Plot Isd-Vsd characteristics
j = 1;
k = 1;
[R,~] = size(isdData);

figure(1)
for i = 1:R
    % Select color based on Vgs range
    if round(vgsData(i,1))>0 && round(vgsData(i,1))<=8
        couleure = couleursPlot{j};
        j = j+1;
    else
        couleure = couleursPlot2{k};
        k = k+1;
    end
    
    % Plot with dual Y-axis
    plot(vsdData(i,:),isdData(i,:),'-','Color',couleure,'LineWidth',2);
    hold on
    grid on
    vgsLegends(i,1) = string(round(vgsData(i,1)));
    xlim([min(min(vsdData)),0]);
    ylim('auto');
end

% Format plot
figure(1)
xlabel('V_{sd} (V)')
ylabel(y1)
title('')
Unite = ' V';
Vgs = 'V_{gs} = ';
vgsLegends = strcat(Vgs,vgsLegends,Unite);
legend(vgsLegends,'Location','southeast');

% Save plots in multiple formats
figure(1)
set(gcf, 'PaperPosition', [0 0 15 10]);
set(gcf, 'PaperSize', [15 10]);

saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot Isd(Vsd).png'))
saveas(gcf, fullfile(pathComponent, strcat(string(componentName),'_plots'), 'Plot Isd(Vsd).pdf'))

end
