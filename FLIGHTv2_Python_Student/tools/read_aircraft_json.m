% Read the course data without FLIGHTv2 Python or JSBSim.
% Run from the extracted student folder; change the file for your assignment.
filename = fullfile('aircraft', 'f16_jsbsim.json');
aircraft = jsondecode(fileread(filename));
fprintf('Aircraft: %s\nFormat: %s\n', aircraft.name, aircraft.format);
disp(aircraft.parameters);       % SI geometry/mass; see propulsion reference
if isfield(aircraft, 'configuration'), disp(aircraft.configuration); end
if isfield(aircraft, 'limits'), disp(aircraft.limits); end
if isfield(aircraft, 'inertia_tensor_kg_m2'), disp(aircraft.inertia_tensor_kg_m2); end
for k = 1:numel(aircraft.functions)
    if iscell(aircraft.functions), entry = aircraft.functions{k};
    else, entry = aircraft.functions(k); end
    fprintf('\n%s\n', entry.name);
    disp(entry.expression);      % May contain nested structs/cells/tables
end
% This reads/displays data. It does not convert multidimensional expressions
% into Stengel's original MATLAB model scripts. See AIRCRAFT_JSON_FORMAT.md.
% For a fully expanded table display, open aircraft_data_viewer.html instead.
