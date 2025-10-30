
function [K] = computing_K_fcn(A, C, Q, R, n_sample, dt)

    K = zeros(size(C, 2), size(C, 1), n_sample); 
    P = zeros(size(C, 2), size(C, 2), n_sample);
    
    rng(5) 
    P(:, :, 1) = rand(size(C, 2));
    R_inv = inv(R);
    
    for i_t = 1:(n_sample-1)
        P_i_t = P(:,:,i_t);

        K(:,:,i_t)   = P_i_t*C'*R_inv;
        P(:,:,i_t+1) = P_i_t + dt.*(A*P_i_t + P_i_t*A' - P_i_t*C'*R_inv*C*P_i_t + Q);
    end

    K(:,:,n_sample)   = P(:,:,n_sample)*C'*R_inv;

end