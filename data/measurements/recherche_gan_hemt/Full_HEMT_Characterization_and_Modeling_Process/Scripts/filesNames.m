function [fileOcCont, fileOcPulse, fileTcCont, fileTcPulse, fileRcPulse, ...
          fileCiss, fileCoss, FileCrss] = filesNames(path, component, idx)

% Initialize file paths
fileOcCont = '';
fileOcPulse = '';
fileTcCont = '';
fileTcPulse = '';
fileRcPulse = '';
fileCiss = '';
fileCoss = '';
FileCrss = '';

% Search for all CSV files that contain the component name and number
if idx == 1
    componentFiles = fullfile(path, strcat('I*-V*', component, '*', '.csv'));
    transistor = dir(componentFiles);  % Import found files

    % Extract filenames for different measurement types
    fileOcCont = transistor(1,1);
    fileOcCont = fileOcCont.name;  % OC continuous measurement filename

    fileOcPulse = transistor(2,1);
    fileOcPulse = fileOcPulse.name;     % OC pulse measurement filename

    fileTcCont = transistor(3,1);
    fileTcCont = fileTcCont.name;  % TC continuous measurement filename

    fileTcPulse = transistor(4,1);
    fileTcPulse = fileTcPulse.name;      % TC pulse measurement filename

    fileRcPulse = transistor(5,1);
    fileRcPulse = fileRcPulse.name;    % OCI pulse measurement filename

elseif idx == 2
    componentFiles = fullfile(path, strcat('C*-V*', component, '*', '.csv'));
    % List all matching files in the directory
    transistor = dir(componentFiles);

    % Extract file name for Ciss measurement (first file)
    fileCiss = transistor(1,1);
    fileCiss = fileCiss.name;

    % Extract file name for Coss measurement (second file)
    fileCoss = transistor(2,1);
    fileCoss = fileCoss.name;

    % Extract file name for Crss measurement (third file)
    fileCrss = transistor(3,1);
    FileCrss = fileCrss.name;
end

end