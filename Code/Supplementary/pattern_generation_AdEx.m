
% This script simulates a simple network composed of two AdEx neurons. 
% It allows the simulation of the four main cases:
%   - Bursting emulative:       perc_em = 1, perc_burst = 1
%   - Bursting non-emulative:   perc_em = 0, perc_burst = 1
%   - Spiking emulative:        perc_em = 1, perc_burst = 0
%   - Spiking non-emulative:    perc_em = 0, perc_burst = 0

clear
clc
close all

start_folder = pwd;

rng(1)

%% size of the network
n_neuron = 2;

%% percentages
perc_em     = 0;
perc_non_em = 1-perc_em;
perc_burst  = 1;
perc_spike  = 1-perc_burst;

if perc_burst == 1
    Vr = -47e-3; % bursting
elseif perc_spike == 1
    Vr = -60e-3; % spiking
end

em_nonem = 5e-11;

%% Avw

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
Avw = Avw .* em_nonem;

if size(Avw, 1) ~= n_neuron
    disp("Change matrix Avw")
    return
end

th_abs_rnd = 0.1 * (em_nonem); % [-th_abs_rnd; th_abs_rnd]
if perc_em < 0.1
    Avw = Avw - th_abs_rnd * (2 * rand(n_neuron) - 1);
    Avw = Avw - diag(diag(Avw)); 
end

%% model parameters

C = 281e-12;        % Farad
gL = 30e-9;         % Siemens
EL = -70.6e-3;      % Volt
VT = -50.4e-3;      % Volt
DeltaT = 2e-3;      % Volt
tau_w = 40e-3;      % Seconds
a_adapt = 4e-9;     % Siemens
b = 0.08e-9;        % Ampere
I_cost = 0.8e-9;    % Ampere
Vth = 0;  

%% simulation time

T = 4000e-3;       
dt = 1e-5;        
t = 0:dt:T;
Nt = length(t);

%% intial values

V = EL * ones(n_neuron, Nt);    
I_input_array = zeros(n_neuron, Nt);
w = zeros(n_neuron, Nt);       
spikes = zeros(n_neuron, Nt);   

%% pattern generation
for k = 1:Nt-1
    V_current = V(:,k);

    new_min = 0.5;
    new_max = 1;

    V_min = -70;
    V_max = 30;

    V_scaled = new_min + ((V_current-V_min)/(V_max-V_min)).*(new_max - new_min);

    I_input = Avw * (2*V_scaled - 1); 

    I_input_array(:, k) = I_input;

    for i = 1:n_neuron

        dV = ( -gL*(V(i,k) - EL) + gL*DeltaT*exp((V(i,k) - VT)/DeltaT) - w(i,k) + I_cost + I_input(i) ) / C;
        dw_i = ( a_adapt*(V(i,k) - EL) - w(i,k) ) / tau_w;

        V(i,k+1) = V(i,k) + dt * dV;
        w(i,k+1) = w(i,k) + dt * dw_i;

        % Spike detection
        if V(i,k+1) >= Vth
            V(i,k) = 0.030;           
            V(i,k+1) = Vr;
            w(i,k+1) = w(i,k+1) + b;
            spikes(i,k) = 1;
        end
    end
end

%% Visualizing results

Fs = 100;
intervallo_x = [2010, 2260];
intervallo_x_sample = intervallo_x.*Fs;

VV = V(:,intervallo_x_sample(1):intervallo_x_sample(2))*1000;

figure
plot(VV(1,:))
hold on
plot(VV(2,:))

%% creation of activation arrays

activation_array = zeros(size(VV));

for i_n = 1:size(VV, 1)
    pattern = VV(i_n, :);
    [pks, locs, w_peak, p] = findpeaks(pattern, 'MinPeakProminence', 30);

    durata_spike = 200; % sample (2ms)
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

        if(abs(Avw_check(i_r, i_c))>th_abs_rnd)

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

%% plot in the case of 2 neurons

N_ms_tot = 4000;
N_sample_tot = Nt-1;

N_ms_plot = 250;
N_sample_plot = N_sample_tot*N_ms_plot/N_ms_tot; % 250ms

if n_neuron > 2
    return
end

title_sub = [];

if perc_em == 0
    title_sub = "Non-emulative";
elseif perc_em == 1
    title_sub = "Emulative";
end

if perc_spike == 0
    title_sub = strcat(title_sub, " Bursting");
elseif perc_spike == 1
    title_sub = strcat(title_sub, " Spiking");
end

spessore_grafico = 1.2;

fig = figure;
set(fig, 'Units', 'centimeters', 'Position', [2 2 14 10])
sgtitle(title_sub, 'FontSize', 12)
subplot(2, 1, 1)
hold on;
plot(t*1000, V(1,:)*1000, 'Color', [16, 206, 206]/255, 'LineWidth', spessore_grafico)
plot(t*1000, V(2,:)*1000, 'Color', [8, 8, 8]/255, 'LineWidth', spessore_grafico)

ylabel("Membrane potential, V (mV)", 'FontSize', 10)
xlim(intervallo_x)
xticks(intervallo_x(1):(diff(intervallo_x)/5):intervallo_x(2))
xticklabels(0:N_ms_plot/5:N_ms_plot)
ylim([-70, 40])
ax = gca;
ax.LineWidth = 1.2;  
box off
set(gca,'TickDir','out');

subplot(2, 1, 2)
hold on;
plot(t*1000, w(1,:)*1e9, 'Color', [16, 206, 206]/255, 'LineWidth', spessore_grafico)
plot(t*1000, w(2,:)*1e9, 'Color', [8, 8, 8]/255, 'LineWidth', spessore_grafico)

xlabel('Time (ms)');
ylabel('Adaptation current, w (nA)');
xlim(intervallo_x)
xticks(intervallo_x(1):(diff(intervallo_x)/5):intervallo_x(2))
xticklabels(0:N_ms_plot/5:N_ms_plot)
ylim([0, 0.5])
ax = gca;
ax.LineWidth = 1.2;  
box off
set(gca,'TickDir','out');

if ~isempty(title_sub)
    warning('off', 'MATLAB:MKDIR:DirectoryExists');
    mkdir Results_Adex_2_neurons
    cd Results_Adex_2_neurons
    filename = title_sub;
    savefig(gcf, filename + '.fig')
    print(gcf, filename + '.png', '-dpng', '-r600')

    save(strcat("SR_", title_sub, ".mat"), 'successful_rate')

end
    
cd(start_folder)


