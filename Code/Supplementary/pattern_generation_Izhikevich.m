
% This script simulates a simple network composed of two Izhikevich neurons. 
% It allows the simulation of the four main cases:
%   - Bursting emulative:       perc_em = 1, perc_burst = 1
%   - Bursting non-emulative:   perc_em = 0, perc_burst = 1
%   - Spiking emulative:        perc_em = 1, perc_burst = 0
%   - Spiking non-emulative:    perc_em = 0, perc_burst = 0

clear
clc
close all

start_folder = pwd;

rng(2)

%% simulation time
tau    = 0.25;
tspan  = 0:tau:500;
nt     = numel(tspan);

%% size of the network
n_neuron  = 2;  

%% percentages
perc_em     = 0;
perc_non_em = 1-perc_em;
perc_burst  = 1;
perc_spike  = 1-perc_burst;

em_nonem_array = 20;

for em_nonem = em_nonem_array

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
    a       = 0.02 * ones(n_neuron,1);
    b       = 0.2  * ones(n_neuron,1);
    
    n_neu_burst = ceil(n_neuron.*perc_burst);
    n_neu_spike = n_neuron - n_neu_burst;
    
    if n_neu_burst + n_neu_spike ~= n_neuron
        disp("error in n_burst/spike")
        return
    end
    
    c_burst = -50 .* ones(1, n_neu_burst);
    c_spike = -65 .* ones(1, n_neu_spike);
    c = [c_burst, c_spike]';
    
    d_burst = 2 .* ones(1, n_neu_burst);
    d_spike = 8 .* ones(1, n_neu_spike);
    d = [d_burst, d_spike]';
    
    I_burst = 15 .* ones(1, n_neu_burst);
    I_spike = 14 .* ones(1, n_neu_spike);
    I_cost = [I_burst, I_spike]';
    
    % Initial conditions
    V = -70 * ones(n_neuron,1);
    u = b .* V;
    
    VV     = zeros(n_neuron, nt);
    uu     = zeros(n_neuron, nt);
    V_scaled_array = zeros(n_neuron, nt);
    
    for k = 1:nt
        t = tspan(k);
    
        new_min = 0.5;
        new_max = 1;
    
        V_min = -70;
        V_max = 30;
    
        V_scaled = new_min + ((V-V_min)/(V_max-V_min)).*(new_max - new_min);

        X = 2*V_scaled - 1;
        
        I_net = Avw * X;         
        
        I = I_net;
        
        dV = 0.04*V.^2 + 5*V + 140 - u + I + I_cost;
        du = a .* (b.*V - u);
        
        V = V + tau * dV;
        u = u + tau * du;
        
        % reset of the threshold
        spk = V > 30;
        VV(spk, k) = 30;           
        V(spk)    = c(spk);        
        u(spk)    = u(spk) + d(spk);
        
        VV(~spk, k) = V(~spk);
        uu(:, k)      = u;

        V_scaled_array(:, k) = new_min + ((VV(:, k)-V_min)/(V_max-V_min)).*(new_max - new_min);

    end
    
    figure; hold on;
    for i = 1:n_neuron
        plot(tspan, VV(i,:), 'DisplayName', sprintf('Neuron %d', i));
    end
    xlabel('Time (ms)');
    ylabel('V (mV)');
    title(em_nonem)
    legend('show');

    %% creation of activation arrays

    activation_array = zeros(size(VV));

    for i_n = 1:size(VV, 1)
        pattern = VV(i_n, :);
        [pks, locs, w, p] = findpeaks(pattern, 'MinPeakProminence', 30);

        durata_spike = 8; % sample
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

end

%% plot in the case of 2 neurons

if n_neuron > 2
    return
end

N_sample_plot = 1000; % 250ms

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
plot(VV(1, 1:1000), 'Color', [16, 206, 206]/255, 'LineWidth', spessore_grafico)
hold on
plot(VV(2, 1:1000), 'Color', [8, 8, 8]/255, 'LineWidth', spessore_grafico)
ylabel("Membrane potential, V (mV)", 'FontSize', 10)
xticks(0:(N_sample_plot/5):N_sample_plot)
xticklabels(0:(N_sample_plot*tau/5):N_sample_plot*tau)
ax = gca;
ax.LineWidth = 1.2;  
box off
set(gca,'TickDir','out');

subplot(2, 1, 2)
plot(uu(1, 1:1000), 'Color', [16, 206, 206]/255, 'LineWidth', spessore_grafico)
hold on
plot(uu(2, 1:1000), 'Color', [8, 8, 8]/255, 'LineWidth', spessore_grafico)
ylabel("Recovery variable, u", 'FontSize', 10)
xlabel("Time (ms)", 'FontSize', 10)
xticks(0:(N_sample_plot/5):N_sample_plot)
xticklabels(0:(N_sample_plot*tau/5):N_sample_plot*tau)
ax = gca;
ax.LineWidth = 1.2; 
box off
set(gca,'TickDir','out');

if ~isempty(title_sub)
    warning('off', 'MATLAB:MKDIR:DirectoryExists');
    mkdir Results_Izhikevich_2_neurons
    cd Results_Izhikevich_2_neurons
    filename = title_sub;
    savefig(gcf, filename + '.fig')
    print(gcf, filename + '.png', '-dpng', '-r600')

    save(strcat("SR_", title_sub, ".mat"), 'successful_rate')

end
    
cd(start_folder)

