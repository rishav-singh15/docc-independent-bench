// hawkes_multi / docc_seq_strict: incorrect
// output 0: got -1923.7271517966644, expected -211.56668528737737 (1/1 entries off)

#include "hawkes_multi_sdfg.h"

extern "C" void hawkes_multi_sdfg(double *t, int64_t n, double T, double mu, double *alpha, double *beta, int64_t K, double *grad_out, int64_t _s0, int64_t _s1, int64_t _s2, double *_docc_ret_0)
{
    double _tmp_11;
    double _tmp_10;
    double tmp_32;
    double dt;
    double tmp_7;
    bool tmp_1;
    double _tmp_2;
    double ll;
    double tmp_30;
    double comp;
    double *_tmp_1;
    double lam;
    double tmp_23;
    int64_t k;
    double tmp_31;
    double _tmp_6;
    double tmp_36;
    int64_t i;
    double tmp_10;
    double tmp_8;
    double tmp_13;
    double tmp_15;
    double inv;
    double tmp_21;
    double _tmp_4;
    double tail;
    double tmp_24;
    double _tmp_8;
    {
        double *_ret = (reinterpret_cast<double *>(malloc(8*K)));
        _tmp_1 = _ret;
    }
    {
        memset(_tmp_1, 0, 8*K);
    }
    // Map
    #pragma clang loop vectorize(enable) interleave(enable)
    for(k = 0;k < 1 + K;k = 1 + k)
    {
        {
            double _in = 0.0;
            double _out;

            _out = _in;

            (reinterpret_cast<double *>(grad_out))[k] = _out;
        }
    }
    {
        k = __daisy_max(0, 1 + K);
    }
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        ll = _out;
    }
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        comp = _out;
    }
    for(i = 0;i < n;i = 1 + i)
    {
        if(0 < i)
        {
            {
                tmp_1 = 1;
            }
        }
        else if(i <= 0)
        {
            {
                tmp_1 = 0;
            }
        }
        if((0 != tmp_1))
        {
            {
                double _in1 = (reinterpret_cast<double *>(t))[i];
                double _in2 = (reinterpret_cast<double *>(t))[-1 + i];
                double _out;

                _out = _in1 - _in2;

                dt = _out;
            }
            // Map
            #pragma clang loop vectorize(enable) interleave(enable)
            for(k = 0;k < K;k = 1 + k)
            {
                {
                    double _in = (reinterpret_cast<double *>(beta))[k];
                    double _out;

                    _out = -_in;

                    tmp_7 = _out;
                }
                {
                    double _in1 = tmp_7;
                    double _in2 = dt;
                    double _out;

                    _out = _in1 * _in2;

                    tmp_8 = _out;
                }
                {
                    double _in1 = tmp_8;
                    double _out;

                    {
                        _out = exp(_in1);
                    }

                    _tmp_2 = _out;
                }
                {
                    double _in1 = 1.0;
                    double _in2 = (reinterpret_cast<double *>(_tmp_1))[k];
                    double _out;

                    _out = _in1 + _in2;

                    tmp_10 = _out;
                }
                {
                    double _in1 = _tmp_2;
                    double _in2 = tmp_10;
                    double _out;

                    _out = _in1 * _in2;

                    (reinterpret_cast<double *>(_tmp_1))[k] = _out;
                }
            }
        }
        {
            double _in = mu;
            double _out;

            _out = _in;

            lam = _out;
        }
        // Reduce
        #pragma clang loop vectorize(enable) interleave(enable)
        for(k = 0;k < K;k = 1 + k)
        {
            {
                double _in1 = (reinterpret_cast<double *>(alpha))[k];
                double _in2 = (reinterpret_cast<double *>(beta))[k];
                double _out;

                _out = _in1 * _in2;

                tmp_13 = _out;
            }
            {
                double _in1 = tmp_13;
                double _in2 = (reinterpret_cast<double *>(_tmp_1))[k];
                double _out;

                _out = _in1 * _in2;

                tmp_15 = _out;
            }
            {
                double _in1 = lam;
                double _in2 = tmp_15;
                double _out;

                _out = _in1 + _in2;

                lam = _out;
            }
        }
        {
            double _in1 = lam;
            double _out;

            {
                _out = log(_in1);
            }

            _tmp_4 = _out;
        }
        {
            double _in1 = 0.0;
            double _in2 = _tmp_4;
            double _out;

            _out = _in1 + _in2;

            ll = _out;
        }
        {
            double _in1 = 1.0;
            double _in2 = lam;
            double _out;

            _out = _in1 / _in2;

            inv = _out;
        }
        {
            double _in1 = (reinterpret_cast<double *>(grad_out))[0];
            double _in2 = inv;
            double _out;

            _out = _in1 + _in2;

            (reinterpret_cast<double *>(grad_out))[0] = _out;
        }
        // Reduce
        #pragma clang loop vectorize(enable) interleave(enable)
        for(k = 0;k < K;k = 1 + k)
        {
            {
                double _in = (reinterpret_cast<double *>(beta))[k];
                double _out;

                _out = -_in;

                tmp_21 = _out;
            }
            {
                double _in1 = T;
                double _in2 = (reinterpret_cast<double *>(t))[i];
                double _out;

                _out = _in1 - _in2;

                tmp_23 = _out;
            }
            {
                double _in1 = tmp_21;
                double _in2 = tmp_23;
                double _out;

                _out = _in1 * _in2;

                tmp_24 = _out;
            }
            {
                double _in1 = tmp_24;
                double _out;

                {
                    _out = exp(_in1);
                }

                _tmp_6 = _out;
            }
            {
                double _in1 = 1.0;
                double _in2 = _tmp_6;
                double _out;

                _out = _in1 - _in2;

                tail = _out;
            }
            {
                double _in1 = (reinterpret_cast<double *>(alpha))[k];
                double _in2 = tail;
                double _out;

                _out = _in1 * _in2;

                _tmp_8 = _out;
            }
            {
                double _in1 = comp;
                double _in2 = _tmp_8;
                double _out;

                _out = _in1 + _in2;

                comp = _out;
            }
            {
                double _in1 = (reinterpret_cast<double *>(beta))[k];
                double _in2 = (reinterpret_cast<double *>(_tmp_1))[k];
                double _out;

                _out = _in1 * _in2;

                tmp_30 = _out;
            }
            {
                double _in1 = tmp_30;
                double _in2 = inv;
                double _out;

                _out = _in1 * _in2;

                tmp_31 = _out;
            }
            {
                double _in1 = (reinterpret_cast<double *>(grad_out))[1 + k];
                double _in2 = tmp_31;
                double _out;

                _out = _in1 + _in2;

                tmp_32 = _out;
            }
            {
                double _in1 = tmp_32;
                double _in2 = tail;
                double _out;

                _out = _in1 - _in2;

                _tmp_10 = _out;
            }
            {
                double _in = _tmp_10;
                double _out;

                _out = _in;

                (reinterpret_cast<double *>(grad_out))[1 + k] = _out;
            }
        }
        {
            k = __daisy_max(0, K);
        }
    }
    {
        double _in1 = mu;
        double _in2 = T;
        double _out;

        _out = _in1 * _in2;

        tmp_36 = _out;
    }
    {
        double _in1 = ll;
        double _in2 = tmp_36;
        double _out;

        _out = _in1 - _in2;

        _tmp_11 = _out;
    }
    {
        double _in1 = _tmp_11;
        double _in2 = comp;
        double _out;

        _out = _in1 - _in2;

        (reinterpret_cast<double *>(_docc_ret_0))[0] = _out;
    }
    {
        double _in1 = (reinterpret_cast<double *>(grad_out))[0];
        double _in2 = T;
        double _out;

        _out = _in1 - _in2;

        (reinterpret_cast<double *>(grad_out))[0] = _out;
    }
    {
        free(_tmp_1);
    }
    return ;

}
