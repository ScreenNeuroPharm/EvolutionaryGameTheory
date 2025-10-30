
% This script simulates a simple network composed of two HH neurons. 
% It allows the simulation of:
%   - Spiking emulative:        perc_em = 1
%   - Spiking non-emulative:    perc_em = 0

clear
clc
close all

start_folder = pwd;

%%

T = 250;      % ms
dt = 0.01;    
K = 0.05;     % coupling strength
I0 = 10;      % current input

%% size of the network
n_neuron = 2;

%% percentages
perc_em = 0;
perc_spike = 1;

%% Avw

grado_di_em_nonem = 20;
Avw = zeros(n_neuron);
for i_colonna = 1:(n_neuron-1)
    Avw(randi(i_colonna), i_colonna + 1) = 1;
end
n_relazioni = sum(Avw(:) == 1);
n_rel_em = round(perc_em * n_relazioni);
n_rel_non_em = n_relazioni - n_rel_em;
indici_relazioni = Avw == 1;
vettore_relazioni_da_modificare = Avw(indici_relazioni);
indici_relazioni_aggiornate = randperm(n_relazioni, n_rel_non_em);
vettore_relazioni_aggiornate = vettore_relazioni_da_modificare;
vettore_relazioni_aggiornate(indici_relazioni_aggiornate) = -1;
Avw(indici_relazioni) = vettore_relazioni_aggiornate;

Avw = Avw + Avw';
Avw = Avw .* grado_di_em_nonem;

if size(Avw, 1) ~= n_neuron
    disp("Change matrix Avw")
    return
end

%% pattern generation

[time, V1, V2, m1, h1, n1, m2, h2, n2] = simulateHH_spiking_continuous_allVar(T, dt, K, I0, Avw, perc_spike);

%% creation of activation array

VV = [V1(200/dt:250/dt); V2(200/dt:250/dt)];

activation_array = zeros(size(VV));

for i_n = 1:size(VV, 1)
    pattern = VV(i_n, :);
    [pks, locs, w, p] = findpeaks(pattern, 'MinPeakProminence', 30);

    figure
    plot(pattern)
    hold on
    plot(locs, pks, '*')

    durata_spike = 2./dt; % sample, 2ms / dt
    durata_dimezzata = round(durata_spike/2);

    for i_peak = locs
        if i_peak <= durata_dimezzata
            activation_array(i_n, 1:i_peak) = 1;
        elseif i_peak > (length(pattern) - durata_dimezzata)
            activation_array(i_n, i_peak:end) = 1;
        else
            activation_array(i_n, i_peak-durata_dimezzata:...
                i_peak+durata_dimezzata) = 1;
        end
    end

end

%% SR
    
Avw_check = triu(Avw);
successfull_rate_matrix = zeros(size(Avw));

for i_r = 1:size(Avw_check, 1)
    for i_c = 1:size(Avw_check, 2)

        if(abs(Avw_check(i_r, i_c))>0)

            Sample_tot = size(VV, 2);

            activation_array_1 = activation_array(i_r, :);
            activation_array_2 = activation_array(i_c, :);

            count_both_zeros = sum(activation_array_1 == 0 & activation_array_2 == 0);
            count_both_ones = sum(activation_array_1 == 1 & activation_array_2 == 1);
            count_one_zero_one_one = sum(activation_array_1 == 0 & activation_array_2 == 1 ...
                | activation_array_1 == 1 & activation_array_2 == 0);

            if(Avw_check(i_r, i_c)>0)
                successfull_rate_matrix(i_r, i_c) = (count_both_zeros ...
                    + count_both_ones)./Sample_tot;
            elseif (Avw_check(i_r, i_c)<0)
                successfull_rate_matrix(i_r, i_c) = (count_both_zeros ...
                    + count_one_zero_one_one)./Sample_tot;
            end
            
        end

    end
end

successful_rate = mean(nonzeros(successfull_rate_matrix));

%% Visualizing results
t_start = 200; % ms
t_end   = 250; % ms

dt = mean(diff(time)); 
idx_start = round(t_start / dt);
idx_end   = round(t_end / dt);
range_idx = idx_start:idx_end;

title_sub = "HH - 2 Neurons";
if exist('perc_em','var')
    if perc_em == 0
        title_sub = "Non-emulative";
    elseif perc_em == 1
        title_sub = "Emulative";
    end
    if exist('perc_spike','var')
        if perc_spike == 0
            title_sub = strcat(title_sub, " Bursting");
        elseif perc_spike == 1
            title_sub = strcat(title_sub, " Spiking");
        end
    end
end

spessore_grafico = 1.2;
color1 = [16, 206, 206]/255;  % neuron 1
color2 = [8, 8, 8]/255;       % neuron 2

fig = figure;
set(fig, 'Units', 'centimeters', 'Position', [2 2 10 10])
sgtitle(title_sub, 'FontSize', 12)

subplot(4,1,1)
plot(time(range_idx), V1(range_idx), 'Color', color1, 'LineWidth', spessore_grafico)
hold on
plot(time(range_idx), V2(range_idx), 'Color', color2, 'LineWidth', spessore_grafico)
xlim([t_start t_end])
ylim([-90 60])
yticks(-90:30:60)
xticks(linspace(t_start, t_end, 6))
xticklabels(0:10:50)
ylabel("V (mV)", 'FontSize', 10)
ax = gca; ax.LineWidth = 1.2; box off; set(gca,'TickDir','out');

subplot(4,1,2)
plot(time(range_idx), m1(range_idx), 'Color', color1, 'LineWidth', spessore_grafico)
hold on
plot(time(range_idx), m2(range_idx), 'Color', color2, 'LineWidth', spessore_grafico)
xlim([t_start t_end])
ylim([0 1])
yticks(0:0.5:1)
xticks(linspace(t_start, t_end, 6))
xticklabels(0:10:50)
ylabel("m", 'FontSize', 10)
ax = gca; ax.LineWidth = 1.2; box off; set(gca,'TickDir','out');

subplot(4,1,3)
plot(time(range_idx), h1(range_idx), 'Color', color1, 'LineWidth', spessore_grafico)
hold on
plot(time(range_idx), h2(range_idx), 'Color', color2, 'LineWidth', spessore_grafico)
xlim([t_start t_end])
ylim([0 1])
yticks(0:0.5:1)
xticks(linspace(t_start, t_end, 6))
xticklabels(0:10:50)
ylabel("h", 'FontSize', 10)
ax = gca; ax.LineWidth = 1.2; box off; set(gca,'TickDir','out');

subplot(4,1,4)
plot(time(range_idx), n1(range_idx), 'Color', color1, 'LineWidth', spessore_grafico)
hold on
plot(time(range_idx), n2(range_idx), 'Color', color2, 'LineWidth', spessore_grafico)
xlim([t_start t_end])
ylim([0 1])
yticks(0:0.5:1)
xticks(linspace(t_start, t_end, 6))
xticklabels(0:10:50)
xlabel("Time (ms)", 'FontSize', 10)
ylabel("n", 'FontSize', 10)
ax = gca; ax.LineWidth = 1.2; box off; set(gca,'TickDir','out');

warning('off', 'MATLAB:MKDIR:DirectoryExists');
mkdir Results_HH_2_neurons
cd Results_HH_2_neurons
filename = title_sub;
savefig(gcf, filename + '.fig')
print(gcf, filename + '.png', '-dpng', '-r600')
cd(start_folder)

