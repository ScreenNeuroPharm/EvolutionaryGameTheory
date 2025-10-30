
function dwtetahatdt = ode_function_pattern_estimation_barray(t, w_teta_hat, t_gen, ...
    real_w_observable, b_array, eta, xr, s, A, C, K, ~, sigma, gamma, interpolazione)

    n_neu = size(real_w_observable, 2);
    dwtetahatdt = zeros(n_neu*3 + n_neu^2, 1);

    for i_neu = 1:n_neu

        b = b_array(i_neu);

        Psi = zeros(3, n_neu);
        Psi(1, :) = 2*w_teta_hat(1 + ((1:n_neu)-1)*3)-1;

        M = gamma*Psi'*C'*sigma; 
        gamma_M = Psi*M;

        x = w_teta_hat(1 + (i_neu-1)*3);
        y = w_teta_hat(2 + (i_neu-1)*3);
        z = w_teta_hat(3 + (i_neu-1)*3);

        vett_real_w_observable = real_w_observable(:, i_neu);
    
        array = abs(t_gen-t);
        [~, indice_primo_minimo] = min(array); 

        if interpolazione == 0
            valore_vero_approssimato = vett_real_w_observable(indice_primo_minimo);
        else
            array_senza_minimo = array;
            array_senza_minimo(indice_primo_minimo) = [];
            secondo_valore_minimo = min(array_senza_minimo);
    
            indice_secondo_minimo = secondo_valore_minimo == array;
    
            if numel(find(indice_secondo_minimo)) == 2
                doppio_index = find(indice_secondo_minimo);
                indice_secondo_minimo = doppio_index(2);
            end
    
            if indice_primo_minimo == indice_secondo_minimo 
                valore_vero_approssimato = vett_real_w_observable(indice_primo_minimo);
            else
            [~, valore_vero_approssimato] = polyxpoly ...
                ([t_gen(indice_primo_minimo), t_gen(indice_secondo_minimo)], ...
                [vett_real_w_observable(indice_primo_minimo), vett_real_w_observable(indice_secondo_minimo)], ...
                [t, t], [-100, 100]);
            end

        end
        error = valore_vero_approssimato - x;

        h = [ -x^3 + b*x^2;
                1-5*x^2; 
               -eta.*s.*xr ];

        teta_hat = w_teta_hat((1:n_neu) + n_neu*3 + (i_neu-1)*n_neu);

        % w_hat
        dwtetahatdt((1:3) + (i_neu-1)*3) = A*[x; y; z] + h + Psi*teta_hat + ...
            (K + gamma_M).*error;

        % teta_hat
        dwtetahatdt((1:n_neu) + n_neu*3 + (i_neu-1)*n_neu) = M.*error;

    end
    
end
