%% maprt_cvx_beamforming.m (Stage 1 V2)
% Faithful MATLAB/CVX port of the paper's beamforming subproblem (P2-1-2),
% V2 fix: Validates original per-user QoS rates R_k >= Gamma_k on every
% randomized w0 candidate (plus deterministic dominant eigenvector of R0)
% so rank-1 recovery never silently breaks user QoS constraints.

function [W_out, R0] = maprt_cvx_beamforming(sc, q0, Gamma)
    Nt = sc.Nt; K = sc.K;
    H = zeros(Nt, K);
    for k = 1:K
        H(:,k) = sc.hk(q0, k);
    end

    sensor_ids = [{[]}, num2cell(1:sc.J)];
    nS = numel(sensor_ids);
    Bmats = cell(nS,1);
    mus = zeros(nS,1);
    for s = 1:nS
        Bmats{s} = sc.Bj(q0, sensor_ids{s});
        mus(s)   = sc.muj(q0, sensor_ids{s});
    end

    cvx_begin sdp quiet
        variable R0(Nt,Nt) hermitian semidefinite
        variable Rk(Nt,Nt,K) hermitian semidefinite
        expression Rtot(Nt,Nt)
        Rtot = R0;
        for k = 1:K
            Rtot = Rtot + Rk(:,:,k);
        end

        expression obj
        obj = 0;
        for s = 1:nS
            obj = obj + mus(s) * real(trace(Bmats{s}'*Bmats{s}*Rtot));
        end

        maximize( obj )
        subject to
            real(trace(Rtot)) <= sc.PT;
            for k = 1:K
                hk = H(:,k);
                interf = sc.sigma2;
                for j = 1:K
                    if j ~= k
                        interf = interf + real(hk'*Rk(:,:,j)*hk);
                    end
                end
                real(hk'*Rk(:,:,k)*hk) >= (2^(Gamma(k) + 1e-6) - 1) * interf;
            end
    cvx_end

    W_comm = zeros(Nt, K);
    for k = 1:K
        hk = H(:,k);
        den = real(hk'*Rk(:,:,k)*hk);
        if den > 1e-15
            W_comm(:,k) = (Rk(:,:,k)*hk) / sqrt(den);
        else
            W_comm(:,k) = hk / max(norm(hk), 1e-12) * 1e-12;
        end
    end

    nTrials = 200;
    [Vv,Dd] = eig((R0+R0')/2);
    Dd = max(Dd,0);
    sqrtR0 = Vv*sqrt(Dd);
    p0 = max(real(trace(R0)), 0);

    bestVal = -Inf; bestW = [];
    for t = 1:nTrials+1
        if t == 1
            [~, idxMax] = max(diag(Dd));
            cand = Vv(:, idxMax) * sqrt(p0);
        else
            xi = (randn(Nt,1)+1i*randn(Nt,1))/sqrt(2);
            cand = sqrtR0*xi;
            if norm(cand) > 1e-12
                cand = cand / norm(cand) * sqrt(p0);
            end
        end
        W_cand = [cand, W_comm];
        if real(trace(W_cand'*W_cand)) > sc.PT*(1+1e-5)
            continue;
        end
        ok = true;
        for k = 1:K
            hk = H(:,k);
            sig = abs(hk'*W_cand(:,k+1))^2;
            interf = sc.sigma2 + sum(abs(hk'*W_cand).^2) - sig;
            if log2(1 + sig/interf) < Gamma(k) - 1e-5
                ok = false; break;
            end
        end
        if ~ok, continue; end
        val = 0;
        for s = 1:nS
            val = val + mus(s)*real(trace(W_cand'*(Bmats{s}'*Bmats{s})*W_cand));
        end
        if val > bestVal
            bestVal = val; bestW = W_cand;
        end
    end
    if isempty(bestW)
        error('No QoS-feasible rank-1 radar recovery found');
    end
    W_out = bestW;
end
