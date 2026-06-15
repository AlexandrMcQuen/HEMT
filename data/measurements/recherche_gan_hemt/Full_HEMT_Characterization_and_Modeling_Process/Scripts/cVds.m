function [C, vds] = cVds(path, file)
%==========================================================================
% CRSS_VDS Reads and analyzes Crss (Reverse Transfer Capacitance) vs Vds (Drain-Source Voltage) data
% Inputs:
%   Path - Directory path where the data file is located
%   Fichier - Name of the data file
%   W - Width parameter used for normalization (typically device width in mm)
% Outputs:
%   C - Capacitance values (in Farads)
%   Cnorm - Normalized capacitance values (C/W in F/mm)
%   Vds - Drain-Source voltage values (in Volts)
%   vect_W - Vector of W values (same size as C)
%
% Author: Salim DAHMANI / Laboratoire Ampère)
%==========================================================================

% Construct full file path by combining directory and filename
file = fullfile(path, file);

% Read data using different methods for different processing needs
C_Vds_Table = readtable(file,'VariableNamingRule', 'preserve');       %#ok<*NASGU> % Read as table for structured access
txt = textread(file, '%s', 'delimiter', '\n');  %#ok<*DTXTRD> % Read as text lines for header parsing
C_Vds_matrix = readmatrix(file);     % Read as matrix for numerical data

% Find the line containing 'DataName' (case-insensitive)
headerLineIdx = find(contains(txt, 'DataName', 'IgnoreCase', true), 1);

if isempty(headerLineIdx)
    error('Header line with "DataName" not found!');
end

% Split the header line into column names (assuming delimiter is comma or tab)
header = strsplit(txt{headerLineIdx}, {',', '\t'});
% Remove spaces
header = strtrim(header);

% Convert to string array (facultatif mais pratique)
header = string(header);

% Find indices of the desired columns
iIds  = find(strcmp(header, 'Ids'));
iVds  = strcmp(header, 'Vds');
iC    = strcmp(header, 'C');
iG    = find(strcmp(header, 'G'));

% Extract component name from the 10th line of the file
componentName = strsplit(txt{10}, ',');
componentName = char(componentName(1, 3));

% Extract recording time from the 9th line of the file
recordTime = strsplit(txt{9}, ',');
recordTime = recordTime(1, 3);

% Find the line where actual data begins by searching for 'DataValue' marker
Datavalue = 'DataValue';
ix = contains(txt, Datavalue);

S = size(txt);
A = S(1, 1);

% Locate the first line containing data values
for i = 1:A
    if ix(i) == 1
        Ligne = i;
        break
    end
end

% Find the section containing dimension information
Dimension1 = 'Dimension1';
ix = contains(txt, Dimension1);

for i = 1:A
    if ix(i) == 1
        Pallier = i;
        break
    end
end

% Determine number of data points from dimension information
Nbr_Pts = strsplit(char(txt(Pallier)), ',');
Nbr_Pts = str2double(Nbr_Pts(2)) + Pallier;

k = 1;
% Find second dimension information if present
Dimension2 = 'Dimension2';
ix = contains(txt, Dimension2);
for i = 1:A
    if ix(i) == 1
        Pallier2 = i;
        break
    end
end

% Extract the data block between header and end marker
C_Vds_data = txt(Pallier:Nbr_Pts);
[row, ~] = size(C_Vds_data);

% Split comma-separated values and convert to numerical format
for i = 1:row
    C_Vds_data_splited(i, :) = strsplit(C_Vds_data{i}, ','); %#ok<*AGROW>
end
C_Vds_data_splited = str2double(C_Vds_data_splited);

% Extract measurement levels and step information (unused in current version)
Levels_data = C_Vds_data_splited(2, 2);
step = (C_Vds_data_splited(1, 2));

% Define data extraction range (adjusting for header rows)
Debut = 4;
Fin = Debut + step - 3;

% Extract capacitance (C), voltage (Vds) values and create W vector
for i = 1:1
    for j = Debut:Fin
        C(i, k) = C_Vds_data_splited(j, iC);    % Capacitance values (3rd column)
        vds(i, k) = C_Vds_data_splited(j, iVds);  % Vds values (2nd column)
        k = k + 1;
    end
    k = 1;
end

% Create dual-axis plot for absolute and normalized capacitance
figure
colororder({'k', 'k'})  % Set consistent color scheme

% Left axis: Absolute capacitance (log scale)
yyaxis left
semilogy(vds, C, 'b', 'LineWidth', 2);
xlim([0, max(vds)])           % Typical Vds range
ylabel('Capacitance (F)')
xlabel('Vds')
ymin = 10^floor(log10(min(C(C>0))));  % smallest positive value
ymax = 10^ceil(log10(max(C)));        % largest value
ylim([ymin ymax])

% Clean up
hold off
clear C_Vds_data_splited
close all
end