function generateLibFile(newFolderPath3, componentReference, vth, b, paramsOC, paramsRC, capacitance, paramsEstimesCapa, QSimplified, hemtModelOC, hemtModelRC, meanCgs, execution_time)
% GENERATELIBFILE Generates a SPICE-compatible .lib file from HEMT fitting results
%
% Inputs:
%   newFolderPath3       - path to output folder
%   componentReference   - string, component name
%   vth, b               - transfer characteristic parameters
%   paramsOC             - vector of Output Characteristics parameters
%   paramsRC             - vector of Reverse Characteristics parameters
%   capacitance          - cell array or table of capacitance names
%   paramsEstimesCapa    - cell array of capacitance parameters
%   QSimplified          - cell array of symbolic expressions for charges
%   hemtModelOC, hemtModelRC - strings of model expressions
%   capaPred             - predicted capacitances (matrix)
%   execution_time       - execution time in seconds

% Get current date/time
t = datetime('now');  
t.Format = 'MMM-dd-yyyy HH:mm:ss';

% Open file
libFileName = fullfile(newFolderPath3, strcat(string(componentReference), '_librairy.lib'));
fid = fopen(libFileName, 'w');
if fid == -1
    error('Cannot open output file.');
end

% Write header
fprintf(fid, '* Generated model on : %s\n\n', char(t));
fprintf(fid, '.subckt %s gate_in drain_in source_in \n\n', string(componentReference));

% Write transfer characteristic parameters
fprintf(fid, '.param\n* Transfer characteristics parameters \n+Vth=%.5f B_TC=%.5f ', vth, b);

% Output characteristics parameters
fprintf(fid, '\n* Output characteristics parameters: \n');
for i = 1:length(paramsOC)
    fprintf(fid, '+k%d = %.6e\n', i, paramsOC(i));
end

% Reverse characteristics parameters
fprintf(fid, '\n* Reverse characteristics parameters: \n');
for i = 1:length(paramsRC)
    fprintf(fid, '+k%d%d = %.6e\n', i, i, paramsRC(i));
end

% Capacitance parameters
for j = 1:height(capacitance)
    params = paramsEstimesCapa{j};         % Estimated parameters
    capa_name = strtrim(capacitance(j,:));   % Capacitance name, ex: 'Cgd'

    % Convert sym to string
    Q_str = char(QSimplified{j});  %#ok<NASGU> % ou string(...) si tu préfères une string MATLAB

    % Make a valid variable name
    varName = matlab.lang.makeValidName(['Q_' capa_name]);
    
    % Create variable dynamically in the function workspace
    eval([varName ' = Q_str;']);


    fprintf(fid, '\n* %s parameters: \n', capa_name);

    % Write capacitance parameters
    for i = 1:length(params)
        fprintf(fid, '+m%d%s = %.6e\n', i, capa_name, params(i));
    end
end

Q_cgd = Q_cgd; %#ok<*NODEF,*ASGSL>
Q_cds = Q_cds;

% Convergence resistances
fprintf(fid,['\n* Convergence resistances \n'...
    'Rdsconv drain_in source_in {10000Meg}\n' ...
    'Rgsconv gate_in source_in {10000Meg}\n' ...
    'Rgdconv drain_in gate_in {10000Meg}\n']);

% Current and capacitance expressions
fprintf(fid, ['\n* Output characteristics model \nB1 drain_in source_in  I=if(v(drain_in,source_in)>0, \n+%s,\n+%s \n+)\n '], hemtModelOC, hemtModelRC);
fprintf(fid, ['\n* Reverse capacitance model \nG_DG drain_in gate_in VALUE = { ddt( \n+%s\n+)} '], Q_cgd);
fprintf(fid, ['\n* Drain-source capacitance model \nG_DS drain_in source_in VALUE = { ddt( \n+%s\n+)} '], Q_cds);
fprintf(fid, ['\n* Gate-source capacitance model \nC_SG source_in gate_in {%e} '], meanCgs);

% End subcircuit
fprintf(fid, '\n\n.ends');

% Execution time
fprintf(fid, ['\n\n* Ampere laboratory/ INSA Lyon, execution time = %.3f seconds'], execution_time);

% Close file
fclose(fid);

end
