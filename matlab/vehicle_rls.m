function [estimates, gate, gamma] = vehicle_rls(phi, y, W, threshold, fastSteps)
% Columns of phi: front/rear slip angle (rad). y: lateral force (kN).
% Methods: RLS, fixed forgetting, gated fixed, gated two-rate.
n = size(phi,1);
estimates = zeros(n,2,4);
gate = true(n,1);
gamma = zeros(n,1);
theta = repmat([60; 60],1,4);
P = repmat(1e4*eye(2),1,1,4);

outerTerms = [phi(:,1).^2, phi(:,1).*phi(:,2), phi(:,2).^2];
prefix = [zeros(1,3); cumsum(outerTerms,1)];
for k = W:n
    terms = (prefix(k+1,:)-prefix(k-W+1,:))/W;
    G = [terms(1), terms(2); terms(2), terms(3)];
    gamma(k) = min(eig(G));
    gate(k) = gamma(k) >= threshold;
end

lastFast = 0;
for k = 1:n
    if k >= W && k > 1 && gate(k) && ~gate(k-1)
        lastFast = k + fastSteps-1;
    end
    factors = [1, 0.985, 0.985, 0.995];
    if k <= lastFast
        factors(4) = 0.970;
    end
    x = phi(k,:)';
    for method = 1:4
        if method <= 2 || gate(k)
            cov = P(:,:,method);
            px = cov*x;
            K = px/(factors(method)+x'*px);
            theta(:,method) = theta(:,method) + K*(y(k)-x'*theta(:,method));
            cov = (cov-K*px')/factors(method);
            P(:,:,method) = (cov+cov')/2;
        end
        estimates(k,:,method) = theta(:,method)';
    end
end
end
