
% This code allows the simulation of multiple neural networks, 
% each with a different number of neurons and varying emulative/non-emulative weights. 
% For example, setting n_neuron_array = [2, 3] and em_nonem_array = [0.1, 0.2] 
% will generate the following simulation cases:
%   - A network with 2 neurons and an emulative/non-emulative weight of 0.1
%   - A network with 2 neurons and an emulative/non-emulative weight of 0.2
%   - A network with 3 neurons and an emulative/non-emulative weight of 0.1
%   - A network with 3 neurons and an emulative/non-emulative weight of 0.2
%
% The user can specify the percentage of emulative/non-emulative neurons, 
% as well as the proportion of spiking/bursting neurons.
%
% The connectivity matrix Avw is generated according to the criteria described 
% in the reference paper.
%
% For each simulated network, the code computes metrics to evaluate:
%   1) The quality of pattern generation using the Success Rate (SR), 
%      in accordance with Evolutionary Game Theory (EGT) principles.
%   2) The performance of the estimation method using the Relative Squared Error (RSE).
%
% This code does not display simulation outputs directly; 
% instead, it saves the workspace corresponding to each simulation. 
% Results can be visualized using the companion script PlotWorkspace.m.

clear
close all

start_folder = pwd;
warning('off', 'MATLAB:MKDIR:DirectoryExists');
rng(5)

%% time vector 
tspan = [0, 500]; 
dt = 0.01;
n_sample = tspan(2)/dt;
tspan = linspace(tspan(1), tspan(2), n_sample);

%% neurons
n_neuron_array = 2; % e.g. [2, 3, 10, 15]
em_nonem_array = 0.3; % e.g. [0.1, 0.15, 0.3]

%% features
% SR - Successful Rate
SR_matrix   = zeros(length(n_neuron_array) + 1, length(em_nonem_array) + 1);
SR_matrix(1, 2:end) = em_nonem_array;
SR_matrix(2:end, 1) = n_neuron_array;
% RSE - Relative Squared Error
RSE_matrix = SR_matrix;

%% iteration parameters
n_iteration = 0;
n_iterations_tot = length(n_neuron_array).*length(em_nonem_array);
i_neu = 1;

%% percentages
perc_em     = 0;
perc_non_em = 1-perc_em;
perc_burst  = 1;
perc_spike  = 1-perc_burst;

%% iterations
for n_neuron = n_neuron_array

    i_neu = i_neu + 1;
    
    for i_em_nonem = 1:length(em_nonem_array)
    
        em_nonem = em_nonem_array(i_em_nonem);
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

        %% b array
        n_neu_burst = ceil(n_neuron.*perc_burst);
        n_neu_spike = n_neuron - n_neu_burst;
        b_burst = 2.5 .* ones(1, n_neu_burst);
        b_spike = 3   .* ones(1, n_neu_spike);
        b_array = [b_burst, b_spike];
        
        %% HR parameters
        eta = 0.01;  
        xr = -1;  
        s = 4;
        
        %% HR system
        A = [0,         1,     -1;
             0,         -1,     0;
             eta.*s,    0,     -eta];
        
        n_eq_diff = size(A,1);
        
        %% initial condition of the states
        initial_conditions = rand(n_neuron*n_eq_diff, 1);
        
        %% initial condition of estimated parameters
        Avw_guess = rand(n_neuron); 
        
        %% output matrix
        C = [1, 0, 0];
        n_uscite = size(C,1);
                
        %% Q and R values
        Q = 2.*0.001.*eye(3);
        R = 0.01;
        
        gamma = 1.*eye(n_neuron);        
        sigma = 1;
        
        %% pattern generation
        options = odeset('RelTol', 1e-6, 'AbsTol', 1e-9);
        [t_gen, real_w] = ode45(@(t_gen_i, w) ode_function_pattern_generation_barray(t_gen_i, w, b_array, eta, xr, s, Avw, A, Q), tspan, initial_conditions);
        real_w_observable = real_w(:, 1 + 3*((1:n_neuron)-1));

        %% successful rate computation
        Avw_check = triu(Avw);
        successful_rate_matrix = zeros(size(Avw));
        for i_r = 1:size(Avw_check, 1)
            for i_c = 1:size(Avw_check, 2)
                if(Avw_check(i_r, i_c)~=0)
                    pattern1 = real_w_observable(:, i_r);
                    pattern2 = real_w_observable(:, i_c);
                    [pks1, locs1, w1, p1] = findpeaks(pattern1, 'MinPeakProminence', 0.5);
                    [pks2, locs2, w2, p2] = findpeaks(pattern2, 'MinPeakProminence', 0.5);
                    
                    activation_array_1 = zeros(size(pattern1));
                    activation_array_2 = zeros(size(pattern2));
                    durata_spike = 5./dt;
                    durata_dimezzata = round(durata_spike/2);
                    for i_peak = locs1'
                        if i_peak <= durata_dimezzata
                            activation_array_1(1:i_peak) = 1;
                        elseif i_peak > (length(pattern1) - durata_dimezzata)
                            activation_array_1(i_peak, end) = 1;
                        else
                            activation_array_1(i_peak-durata_dimezzata:...
                                i_peak+durata_dimezzata) = 1;
                        end
                    end
        
                    for i_peak = locs2'
                        if i_peak <= durata_dimezzata
                            activation_array_2(1:i_peak) = 1;
                        elseif i_peak > (length(pattern2) - durata_dimezzata)
                            activation_array_2(i_peak, end) = 1;
                        else
                            activation_array_2(i_peak-durata_dimezzata:...
                                i_peak+durata_dimezzata) = 1;
                        end
                    end

                    Sample_tot = length(pattern1);
                    for i_t = 1:Sample_tot
        
                        count_both_zeros = sum(activation_array_1 == 0 & activation_array_2 == 0);
                        count_both_ones = sum(activation_array_1 == 1 & activation_array_2 == 1);
                        count_one_zero_one_one = sum(activation_array_1 == 0 & activation_array_2 == 1 ...
                            | activation_array_1 == 1 & activation_array_2 == 0);
        
                        if(Avw_check(i_r, i_c)>0)
                            successful_rate_matrix(i_r, i_c) = (count_both_zeros ...
                                + count_both_ones)./Sample_tot;
                        elseif (Avw_check(i_r, i_c)<0)
                            successful_rate_matrix(i_r, i_c) = (count_both_zeros ...
                                + count_one_zero_one_one)./Sample_tot;
                        end
                    end
                end
        
            end
        end
        
        successful_rate = mean(nonzeros(successful_rate_matrix));
        
        %% tspan and initial conditions
        new_initial_conditions = rand(n_neuron*n_eq_diff + n_neuron^2, 1);
        % computing K
        dt_K = 0.001;
        n_sample = tspan(end)/dt_K;
        [K] = computing_K_fcn(A, C, Q, R, n_sample, dt_K);
        K = K(:, :, end);        
        interpolazione = 0;
        
        %% estimation
        [estimation_time_vector, estimated_w] = ode45(@(t, w_teta_hat) ode_function_pattern_estimation_barray ...
            (t, w_teta_hat, t_gen, real_w_observable, b_array, eta, xr, s, A, C, K, R, sigma, gamma, interpolazione), ... 
            t_gen, new_initial_conditions);
        
        n_sample_regime = ceil(length(t_gen)./100); 
        Avw_estimated = estimated_w((end-n_sample_regime):end, (end+1-n_neuron^2):end);
        Avw_estimated = reshape(mean(Avw_estimated), [n_neuron, n_neuron]);
        
        RSE = RSE_fcn(Avw, Avw_estimated);
        RSE_matrix(i_neu, i_em_nonem + 1) = RSE;

        SR_matrix(i_neu, i_em_nonem + 1) = successful_rate;
        
        n_iteration = n_iteration + 1;
        disp(strcat("iteration ", string(n_iteration), " of ", string(n_iterations_tot)))

        %% saving workspace

        cd(start_folder)
        mkdir("Workspaces")
        cd   ("Workspaces")
        mkdir(strcat("T_", string(tspan(end)), "_dt_", string(dt), ...
           "_p_burst_", string(perc_burst), "_p_spike_", string(perc_spike), ...
           "_p_em_", string(perc_em), "_p_non_em_", string(perc_non_em)))
        cd   (strcat("T_", string(tspan(end)), "_dt_", string(dt), ...
           "_p_burst_", string(perc_burst), "_p_spike_", string(perc_spike), ...
           "_p_em_", string(perc_em), "_p_non_em_", string(perc_non_em)))
        save(strcat("Workspace_N_", string(n_neuron), ...
           "_n_burst_", string(n_neu_burst), "_n_spike_", string(n_neu_spike), ...
           "_n_em_", string(n_rel_em), "_n_non_em_", string(n_rel_non_em), ...
           "_grado_", string(em_nonem), ".mat"), '-v7.3')

        cd(start_folder)

    end

end

cd(start_folder)
