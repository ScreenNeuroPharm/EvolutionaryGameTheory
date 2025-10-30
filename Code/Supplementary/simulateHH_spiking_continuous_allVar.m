
function [time, V1_trace, V2_trace, m1_trace, h1_trace, n1_trace, m2_trace, h2_trace, n2_trace] = simulateHH_spiking_continuous_allVar(T, dt, K, I0, Avw, ~)

    %% HH parameters
    C = 1; gNa = 120; gK = 36; gL = 0.3;
    ENa = 50; EK = -77; EL = -54.4;

    time = 0:dt:T;
    N = length(time);

    %% Initial conditions
    V1 = -65; V2 = -64.5;
    [m1,h1,n1] = init_gating(V1);
    [m2,h2,n2] = init_gating(V2);

    V1_trace = zeros(1,N); V2_trace = zeros(1,N);
    m1_trace = zeros(1,N); h1_trace = zeros(1,N); n1_trace = zeros(1,N);
    m2_trace = zeros(1,N); h2_trace = zeros(1,N); n2_trace = zeros(1,N);

    %% Simulation (RK4)
    for t_idx = 1:N

        V1_trace(t_idx) = V1; V2_trace(t_idx) = V2;
        m1_trace(t_idx) = m1; h1_trace(t_idx) = h1; n1_trace(t_idx) = n1;
        m2_trace(t_idx) = m2; h2_trace(t_idx) = h2; n2_trace(t_idx) = n2;

        y = [V1; m1; h1; n1; V2; m2; h2; n2];

        % RK4
        k1 = dt * HH_derivatives(y,C,gNa,gK,gL,ENa,EK,EL,K,I0, Avw);
        k2 = dt * HH_derivatives(y+k1/2,C,gNa,gK,gL,ENa,EK,EL,K,I0, Avw);
        k3 = dt * HH_derivatives(y+k2/2,C,gNa,gK,gL,ENa,EK,EL,K,I0, Avw);
        k4 = dt * HH_derivatives(y+k3,C,gNa,gK,gL,ENa,EK,EL,K,I0, Avw);

        y = y + (k1 + 2*k2 + 2*k3 + k4)/6;

        V1 = y(1); m1 = y(2); h1 = y(3); n1 = y(4);
        V2 = y(5); m2 = y(6); h2 = y(7); n2 = y(8);
    end
end

%% ---------------- Subfunction: HH derivatives ----------------
function dy = HH_derivatives(y,C,gNa,gK,gL,ENa,EK,EL,K,I0, Avw)
    V1=y(1); m1=y(2); h1=y(3); n1=y(4);
    V2=y(5); m2=y(6); h2=y(7); n2=y(8);

    I_Na1 = gNa*m1^3*h1*(V1-ENa); I_K1 = gK*n1^4*(V1-EK); I_L1 = gL*(V1-EL);
    I_Na2 = gNa*m2^3*h2*(V2-ENa); I_K2 = gK*n2^4*(V2-EK); I_L2 = gL*(V2-EL);

    % Derivate gating
    [dm1, dh1, dn1] = gating(V1,m1,h1,n1);
    [dm2, dh2, dn2] = gating(V2,m2,h2,n2);

    V_min = -70; V_max = 50;
    V_scaled = 0.5 + (([V1; V2]-V_min)/(V_max-V_min)) * 0.5;
    I_net = Avw * (2*V_scaled - 1);

    dV1 = (I0 - I_Na1 - I_K1 - I_L1 + I_net(1))/C;
    dV2 = (I0 - I_Na2 - I_K2 - I_L2 + I_net(2))/C;

    dy = [dV1; dm1; dh1; dn1; dV2; dm2; dh2; dn2];
end

%% ---------------- Subfunction: gating ----------------
function [dm, dh, dn] = gating(V,m,h,n)
    alpha_m = 0.1*(V+40)./(1 - exp(-(V+40)/10));
    beta_m  = 4*exp(-(V+65)/18);
    alpha_h = 0.07*exp(-(V+65)/20);
    beta_h  = 1./(1 + exp(-(V+35)/10));
    alpha_n = 0.01*(V+55)./(1 - exp(-(V+55)/10));
    beta_n  = 0.125*exp(-(V+65)/80);

    dm = alpha_m*(1-m) - beta_m*m;
    dh = alpha_h*(1-h) - beta_h*h;
    dn = alpha_n*(1-n) - beta_n*n;
end

%% ---------------- Subfunction: init_gating ----------------
function [m,h,n] = init_gating(V)
    alpha_m = 0.1*(V+40)/(1-exp(-(V+40)/10));
    beta_m  = 4*exp(-(V+65)/18);
    alpha_h = 0.07*exp(-(V+65)/20);
    beta_h  = 1/(1+exp(-(V+35)/10));
    alpha_n = 0.01*(V+55)/(1-exp(-(V+55)/10));
    beta_n  = 0.125*exp(-(V+65)/80);

    m = alpha_m/(alpha_m+beta_m);
    h = alpha_h/(alpha_h+beta_h);
    n = alpha_n/(alpha_n+beta_n);
end
