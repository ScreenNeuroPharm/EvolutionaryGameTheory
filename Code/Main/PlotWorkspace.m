
% This script allows the user to select a workspace generated with MAIN.m 
% and produces plots describing both the pattern generation 
% and the state/parameter estimation results.

clear
close all

start_folder = pwd;

[file, path] = uigetfile('*.mat', 'Select the workspace');

if file ~= 0
    fullFilePath = fullfile(path, file);
    load(fullFilePath)
else
    disp('No file selected.');
end

%% pattern generation
figure('Name', 'Generation')
title('Pattern Generation', 'FontSize', 14)
hold on  
for i_neu = 1:n_neuron
    plot(t_gen, real_w_observable(:, i_neu))
end

box off
set(gca, 'TickDir', 'out')
set(gca, 'LineWidth', 1.2)
legend('Neuron 1', 'Neuron 2')
title('Pattern Generation')
ylabel('Intracellular Membrane Potential')
xlabel('Time (samples)')
ylim([-3, 3])

%% parameter estimation

% Parameter and state estimation plots are shown only for the first
% neuron to prevent exponential figure growth with increasing neuron count
for i_plot = 1
    a_vw_titles = strings(1, n_neuron);

    for i_neu = 1:n_neuron
        a_vw_titles(i_neu) = strcat("a", string(i_plot), string(i_neu));
    end
    parametri_var_title = ["x1", "x2", "x3", a_vw_titles];
    true_values = [real_w, repmat(reshape(Avw, [1, n_neuron^2]), [size(real_w, 1), 1])];
    estimated_results = estimated_w;

    for i=1:n_eq_diff
        figure('Name', 'State Estimation')
        plot(t_gen, true_values(:, i + (i_plot-1)*n_eq_diff), '--')
        hold on
        plot(estimation_time_vector, estimated_results(:, i + (i_plot-1)*n_eq_diff))
        title(parametri_var_title(i))
    end

    for i=1:n_neuron
        figure('Name', 'Parameter Estimation')
        plot(t_gen, true_values(:, i + n_eq_diff*n_neuron + (i_plot-1)*n_neuron), '--')
        hold on
        plot(estimation_time_vector, estimated_results(:, i + n_eq_diff*n_neuron + (i_plot-1)*n_neuron))
        title(parametri_var_title(i+n_eq_diff))
    end
    legend('true', 'estimated')

end

