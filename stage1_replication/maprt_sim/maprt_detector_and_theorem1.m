%% maprt_detector_and_theorem1.m
% Self-contained MATLAB port of detector.py + theorem1_validation.py.
% No CVX / optimization toolbox needed -- just base MATLAB + Statistics
% and Machine Learning Toolbox (for chi2cdf/ncx2cdf/chi2inv).
%
% Implements:
%   - closed-form asymptotic Pd for MAPRT (Theorem 1, Eq. 14) and the
%     classical closed-form Swerling-I GLRT Pd = PFA^(1/(1+SNR)).
%   - the EXACT finite-L MAPRT statistic (derived in the accompanying
%     Python detector.py docstring) and a Monte-Carlo test of how well
%     Theorem 1's asymptotic chi2 law fits it at L = 30 (the paper's own
%     operating point) -- this is the "empirically test Theorem 1's chi2
%     fit at L=30" deliverable from the presentation's Extension 2 / Slide 33.

function maprt_detector_and_theorem1()

    PFA = 1e-5;
    N_TRIALS = 200000;
    L_list = [10, 30, 100, 1000];

    % Representative per-AP operating point (mirrors theorem1_validation.py):
    % a target-matched, full-power single-beam precoder at the paper's
    % initial geometry, with the same eps2 calibration note as model.py
    % (the paper never publishes a numeric RCS variance).
    G_per_snapshot = 14.124481081703847;   % see chat/derivation notes
    sigma_j2 = 4.782262813926604e-19 * 2.5e5;  % betaj(eps2=1) * eps2_calibrated
    sigma2 = 1e-11;

    xi = chi2inv(1-PFA, 2);   % pfa threshold, Slide 13

    fprintf('%6s %8s %8s %8s %10s %10s %8s %8s\n', ...
        'L','rho_j','KS(H0)','KS(H1)','PFA_emp','PFA_tgt','Pd_emp','Pd_Thm1');

    figure('Position',[100 100 1400 350]);
    for i = 1:numel(L_list)
        L = L_list(i);
        Gj = G_per_snapshot * L;
        SNR = sigma_j2*Gj/sigma2;
        rho = 2*(SNR+1);

        % Exact finite-L statistic (closed form, see detector.py docstring):
        %   T = 2|s|^2 / (sigma2*Gj + sigma2^2/sigma_j2),  s = d^H y
        %   H0: s ~ CN(0, sigma2*Gj)
        %   H1: s ~ CN(0, Gj^2*sigma_j2 + sigma2*Gj)   (Swerling-I, alpha marginalized)
        denom = sigma2*Gj + sigma2^2/sigma_j2;

        var_s_H0 = sigma2*Gj;
        s0 = sqrt(var_s_H0/2)*(randn(N_TRIALS,1)+1i*randn(N_TRIALS,1));
        T0 = 2*abs(s0).^2/denom;

        var_s_H1 = Gj^2*sigma_j2 + sigma2*Gj;
        s1 = sqrt(var_s_H1/2)*(randn(N_TRIALS,1)+1i*randn(N_TRIALS,1));
        T1 = 2*abs(s1).^2/denom;

        % KS distance vs. Theorem 1's asymptotic prediction
        xs0 = sort(T0);
        ks0 = max(abs((1:N_TRIALS)'/N_TRIALS - chi2cdf(xs0,2)));
        xs1 = sort(T1);
        ks1 = max(abs((1:N_TRIALS)'/N_TRIALS - ncx2cdf(xs1,2,rho)));

        pfa_emp = mean(T0 > xi);
        pd_emp = mean(T1 > xi);
        pd_thm1 = 1 - ncx2cdf(xi, 2, rho);

        fprintf('%6d %8.2f %8.4f %8.4f %10.2e %10.2e %8.4f %8.4f\n', ...
            L, rho, ks0, ks1, pfa_emp, PFA, pd_emp, pd_thm1);

        subplot(1, numel(L_list), i);
        grid_x = linspace(0, prctile(T1,99.5), 400);
        ecdf_vals = arrayfun(@(g) mean(T1<=g), grid_x);
        plot(grid_x, ecdf_vals, 'b-', 'DisplayName','Empirical (exact finite-L)'); hold on;
        plot(grid_x, ncx2cdf(grid_x,2,rho), 'r--', 'DisplayName','Theorem 1 (asymptotic ncx2)');
        xline(xi, ':', 'Color',[0.5 0.5 0.5]);
        title(sprintf('L = %d, KS(H1) = %.4f', L, ks1));
        xlabel('T(y)'); if i==1, ylabel('CDF under H1'); legend('Location','southeast'); end
    end
    sgtitle(sprintf('Theorem 1 validation: exact finite-L MAPRT statistic vs. asymptotic chi2 (PFA=%.0e)', PFA));
    saveas(gcf, 'theorem1_validation_matlab.png');
end

function pd = pd_maprt(sigma_j2, Gj, sigma2, pfa)
    xi = chi2inv(1-pfa, 2);
    rho = 2*(sigma_j2*Gj/sigma2 + 1);
    pd = 1 - ncx2cdf(xi, 2, rho);
end

function pd = pd_glrt(sigma_j2, Gj, sigma2, pfa)
    SNR = sigma_j2*Gj/sigma2;
    pd = pfa^(1/(1+SNR));
end
